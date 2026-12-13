"""Pixal3D multiview conditioning for a calibrated orbit of game sprites."""
import math
import torch
import comfy.utils
from comfy_api.latest import ComfyExtension, IO
from comfy_extras import nodes_trellis2 as native


class RoRPixal3DGameCamera(native.Pixal3DMultiViewConditioning):
    @classmethod
    def define_schema(cls):
        schema=super().define_schema()
        schema.node_id='RoRPixal3DGameCamera'
        schema.display_name='Pixal3D Multi-View Game Camera'
        schema.inputs.insert(2,IO.Float.Input('elevation',default=30.0,min=-85.0,max=85.0,step=.5))
        return schema

    @classmethod
    def execute(cls,clip_vision_model,fov,elevation,front=None,left=None,back=None,right=None):
        views={k:v for k,v in [('front',front),('left',left),('back',back),('right',right)] if v is not None}
        if not views:raise ValueError('Connect at least one view.')
        count=len(views);batch=max(v.shape[0] for v in views.values());frames=[]
        for i in range(batch):
            for image in views.values():
                frame=image[i%image.shape[0]][None]
                if frame.shape[-1]==4:frame=frame[...,:3]*frame[...,3:4]
                if frame.shape[1:3]!=(1024,1024):
                    frame=comfy.utils.common_upscale(frame.movedim(-1,1),1024,1024,'lanczos','disabled').movedim(1,-1)
                frames.append(frame)
        fov=math.radians(float(fov));first=native._VIEW_AZIMUTHS[next(iter(views))]
        azimuths=[native._VIEW_AZIMUTHS[key]-first for key in views]
        rig=native._orbit_camera_to_world(azimuths,[float(elevation)]*count,native._VIEW_PAD*.5/math.tan(fov/2))
        return native._build_pixal3d_conditioning(clip_vision_model,torch.cat(frames),rig.repeat(batch,1,1),
            torch.full((batch*count,),fov),torch.ones(batch),num_views=count)


class GameCameraExtension(ComfyExtension):
    async def get_node_list(self):return [RoRPixal3DGameCamera]

async def comfy_entrypoint():return GameCameraExtension()
