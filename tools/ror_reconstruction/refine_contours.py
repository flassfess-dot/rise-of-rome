"""Optimise the actual skinned GLB pose against all registered sprite contours.
No neural network or learned prior. Uses the local CUDA runtime bundled with torch.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import torch

ptr=ct.c_void_p
size=ct.c_size_t


class Kernels:
    def __init__(self):
        torch.cuda.init()
        torch.empty(1, device="cuda")
        self.driver=ct.WinDLL("nvcuda.dll")
        lib=Path(torch.__file__).parent/"lib"
        rtc=ct.CDLL(str(next(lib.glob("nvrtc64_*.dll"))))
        def check(err):
            if err:
                raise RuntimeError(f"CUDA compiler error {err}")
        program=ptr()
        code=Path(__file__).with_name("refine_raster.cu").read_bytes()+Path(__file__).with_name("refine_constraints.cu").read_bytes()
        check(rtc.nvrtcCreateProgram(ct.byref(program),code,b"refine.cu",0,None,None))
        try:
            major,minor=torch.cuda.get_device_capability()
            opts=(ct.c_char_p*2)(f"--gpu-architecture=compute_{major}{minor}".encode(),b"--std=c++14")
            err=rtc.nvrtcCompileProgram(program,len(opts),opts)
            length=size()
            if err:
                check(rtc.nvrtcGetProgramLogSize(program,ct.byref(length)))
                buf=ct.create_string_buffer(length.value)
                check(rtc.nvrtcGetProgramLog(program,buf))
                raise RuntimeError(buf.value.decode(errors="replace"))
            check(rtc.nvrtcGetPTXSize(program,ct.byref(length)))
            buf=ct.create_string_buffer(length.value)
            check(rtc.nvrtcGetPTX(program,buf))
        finally:
            rtc.nvrtcDestroyProgram(ct.byref(program))
        self.module=ptr()
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module),buf))
        self.functions={}
        for name in ("project","depth","contour","contour_priority","atlas_coords","index_faces","crossings","distance_rows","distance_cols","ray_conflict","coverage_changes","fit_metric","phase_colour_error","phase_colour_step"):
            func=ptr()
            self.check(self.driver.cuModuleGetFunction(ct.byref(func),self.module,name.encode()))
            self.functions[name]=func

    def check(self,err):
        if err:
            msg=ct.c_char_p()
            self.driver.cuGetErrorString(err,ct.byref(msg))
            raise RuntimeError(f"CUDA driver error {err}: {msg.value}")

    def call(self,name,n,views,phases,*args):
        values=[]
        for arg in args:
            if isinstance(arg,torch.Tensor):
                if not arg.is_cuda or not arg.is_contiguous() or arg.dtype not in (torch.float32,torch.int32):
                    raise ValueError(f"Bad tensor in {name}")
                values.append(ptr(arg.data_ptr()))
            elif isinstance(arg,float):
                values.append(ct.c_float(arg))
            else:
                values.append(ct.c_int(arg))
        params=(ptr*len(values))(*(ct.addressof(i) for i in values))
        stream=ptr(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name],(n+127)//128,views,phases,
                                              128,1,1,0,stream,params,None))


def edge_faces(triangles):
    a,b,c=np.array(triangles).T
    edges=np.column_stack([np.r_[a,b,c],np.r_[b,c,a],np.r_[c,a,b]])
    edges[:,:2].sort(axis=1)
    edges=edges[np.lexsort((edges[:,1],edges[:,0]))]
    if not np.array_equal(edges[::2,:2],edges[1::2,:2]):
        raise ValueError("Nonmanifold edges")
    return np.column_stack([edges[::2],edges[1::2,2]])


def gpu(value,kind=torch.float32):
    data=np.ascontiguousarray(value)
    return torch.as_tensor(data if data.flags.writeable else data.copy(),device="cuda",dtype=kind)


def signed_distance(alpha):
    mask=alpha>127
    outside=ndi.distance_transform_edt(~mask)
    inside=ndi.distance_transform_edt(mask)
    return np.where(mask,.5-inside,outside-.5).astype(np.float32)


def distance_images(k,alpha,dest):
    views,s,h=alpha.shape
    if h!=s or dest.shape!=alpha.shape or dest.dtype!=torch.float32:
        raise ValueError("Invalid distance image dimensions")
    src=gpu(alpha,torch.int32)
    rows=torch.empty_like(src)
    k.call("distance_rows",s*s,views,1,src,rows,s)
    k.call("distance_cols",s*s,views,1,rows,dest,s)


class Silhouettes:
    def __init__(self,seq,angle,mesh,views=tuple(range(32))):
        self.k=Kernels()
        self.n=len(mesh.vertices)
        self.faces=gpu(mesh.faces,torch.int32)
        self.edges=gpu(edge_faces(mesh.faces),torch.int32)
        self.views=len(views)
        o=seq.orbit
        self.s=o.canvas_size
        self.cams=gpu(np.stack([np.column_stack([o.basis(d,angle),[*o.anchor,0]]) for d in views]))
        self.sdf=torch.empty((seq.period,self.views,self.s,self.s),device='cuda')
        for p in range(seq.period):
            images=np.stack([np.asarray(seq.frame(d,p).getchannel("A")) for d in views])
            distance_images(self.k,images,self.sdf[p])

    @torch.no_grad()
    def forces(self,xyz,limit=5.,indices=None,fine=0.,per_view=False,priority=None):
        data=self.sdf if indices is None else self.sdf[:,indices].contiguous()
        cams=self.cams if indices is None else self.cams[indices].contiguous()
        t,d,s,_=data.shape
        if priority is not None and (priority.shape!=(t,d) or priority.dtype!=torch.float32
                or priority.device!=data.device or not priority.is_contiguous()):
            raise ValueError("Check frame weights")
        if xyz.shape!=(t,self.n,3):raise ValueError("Invalid positions")
        # Bound the transient raster buffers when working on large sheets.
        batch=max(1,38_000_000//(d*s*s))
        if t<=batch:
            args=() if priority is None else (priority,)
            grad,scores=self._slice(xyz,limit,cams,data,fine,*args)
            return grad,scores if per_view else scores.mean()
        result=torch.empty_like(xyz)
        scores=[]
        for start in range(0,t,batch):
            stop=min(start+batch,t)
            args=() if priority is None else (priority[start:stop],)
            grad,match=self._slice(xyz[start:stop],limit,cams,data[start:stop],fine,*args)
            result[start:stop]=grad
            scores.append(match)
        scores=torch.cat(scores)
        return result,scores if per_view else scores.mean()

    def _slice(self,xyz,limit,cams,data,fine,priority=None):
        t,d,s,_=data.shape
        n=self.n
        a=torch.empty((t,d,n,3),device='cuda')
        z=torch.zeros((t,d,s,s),device='cuda',dtype=torch.int32)
        grad=torch.zeros_like(xyz)
        self.k.call("project",n,d,t,xyz,cams,a,n)
        self.k.call("depth",len(self.faces),d,t,a,self.faces,z,n,len(self.faces),s)
        extra=() if priority is None else (priority,)
        self.k.call("contour_priority" if extra else "contour",len(self.edges),d,t,a,self.edges,
                    cams,z,data,grad,n,len(self.edges),s,float(limit),float(fine),*extra)
        inside=data<0
        drawn=z!=0
        score=((inside&drawn).sum((2,3))/(inside|drawn).sum((2,3)))
        return grad/d,score