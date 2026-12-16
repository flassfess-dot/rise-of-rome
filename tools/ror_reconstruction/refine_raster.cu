// Orthographic visibility and contour pressure in source pixel units.
// Inputs are contiguous CUDA float/int tensors passed by refine_contours.py.
struct P {
    float x,y,z;
    __device__ P operator-(P a) const {return {x-a.x,y-a.y,z-a.z};}
    __device__ P operator+(P a) const {return {x+a.x,y+a.y,z+a.z};}
    __device__ P operator*(float s) const {return {x*s,y*s,z*s};}
};
__device__ float dotp(P v,const float* b) {
    return v.x*b[0]+v.y*b[1]+v.z*b[2]+b[3];
}
__device__ float cross2(P a,P b){return a.x*b.y-a.y*b.x;}
extern "C" __global__ void project(const P* xyz,const float* cams,P* uv,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const float* b=cams+12*blockIdx.y;
    P v=xyz[blockIdx.z*n+i];
    uv[(blockIdx.z*gridDim.y+blockIdx.y)*n+i]={dotp(v,b),dotp(v,b+4),dotp(v,b+8)};
}
extern "C" __global__ void depth(const P* uv,const int* faces,unsigned* zbuf,int n,int nf,int s) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=nf)return;
    int j=blockIdx.z*gridDim.y+blockIdx.y;
    uv+=j*n;
    zbuf+=j*s*s;
    faces+=i*3;
    P a=uv[faces[0]],b=uv[faces[1]],c=uv[faces[2]];
    float det=cross2(b-a,c-a);
    if(fabsf(det)<1e-8f)return;
    int x0=max(0,(int)ceilf(fminf(a.x,fminf(b.x,c.x))));
    int x1=min(s-1,(int)floorf(fmaxf(a.x,fmaxf(b.x,c.x))));
    int y0=max(0,(int)ceilf(fminf(a.y,fminf(b.y,c.y))));
    int y1=min(s-1,(int)floorf(fmaxf(a.y,fmaxf(b.y,c.y))));
    b=b-a;c=c-a;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        P q={x-a.x,y-a.y,0.f};
        float u=cross2(q,c)/det,v=cross2(b,q)/det;
        if(u>=-1e-5f&&v>=-1e-5f&&u+v<=1.00001f)
            atomicMax(zbuf+y*s+x,__float_as_uint(2048.f+a.z+u*b.z+v*c.z));
    }
}
__device__ void add(P* dest,P a) {
    atomicAdd(&dest->x,a.x);atomicAdd(&dest->y,a.y);atomicAdd(&dest->z,a.z);
}
__device__ void contour_force(const P* uv,const int* edges,const float* cams,
    const unsigned* zbuf,const float* sdf,P* grad,int n,int ne,int s,float limit,float fine,const float* importance) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=ne)return;
    int j=blockIdx.z*gridDim.y+blockIdx.y;
    uv+=j*n;zbuf+=j*s*s;sdf+=j*s*s;edges+=4*i;grad+=blockIdx.z*n;
    P a=uv[edges[0]],b=uv[edges[1]],e=b-a;
    float first=cross2(e,uv[edges[2]]-a),second=cross2(e,uv[edges[3]]-a);
    // The opposite vertices of an outline edge lie on the same side in projection.
    if(first*second<=0.f)return;
    float len=sqrtf(e.x*e.x+e.y*e.y);
    if(len<.01f)return;
    // Both opposite vertices project on the interior side of this edge.
    float nx=copysignf(1.f,first)*e.y/len,ny=-copysignf(1.f,first)*e.x/len;
    int samples=min(128,(int)ceilf(len*1.35f));
    float l=0.f,r=0.f;
    float refine=fminf(1.f,fmaxf(0.f,fine-3.f));
    float robust=fminf(1.f,fmaxf(0.f,fine-2.f));
    float sharpen=fminf(1.f,fmaxf(0.f,fine-1.f));
    fine=fminf(1.f,fine);
    for(int k=0;k<samples;k++) {
        float t=(k+.5f)/samples;
        P p=a+e*t;
        if(p.x<1.6f||p.y<1.6f||p.x>=s-2.6f||p.y>=s-2.6f)continue;
        int outside=int(p.y+.5f+.81f*ny)*s+int(p.x+.5f+.81f*nx);
        if(zbuf[outside])continue;
        int mid=int(p.y+.5f)*s+int(p.x+.5f);
        if(__uint_as_float(zbuf[mid])>p.z+2051.f)continue;
        int x=int(p.x),y=int(p.y);
        float h=p.x-x,v=p.y-y;
        const float* q=sdf+y*s+x;
        float delta=((1-h)*q[0]+h*q[1])*(1-v)+v*((1-h)*q[s]+h*q[s+1]);
        float weight=fmaxf(-limit,fminf(limit,delta))*len/samples;
        weight*=(1.f-.86f*fine)*(1.f-.90f*sharpen)*(1.f-refine);
        l+=weight*(1-t);r+=weight*t;
    }
    // A resampled distance field rounds off sharp corners. Once the gross
    // motion agrees, penalise missing or extra samples at native positions.
    if(fine>0.f && len<40.f) {
        int x0=max(0,(int)ceilf(fminf(a.x,b.x)-1.2f));
        int x1=min(s-1,(int)floorf(fmaxf(a.x,b.x)+1.2f));
        int y0=max(0,(int)ceilf(fminf(a.y,b.y)-1.2f));
        int y1=min(s-1,(int)floorf(fmaxf(a.y,b.y)+1.2f));
        for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
            float u=x-a.x,v=y-a.y;
            float m=u*nx+v*ny;
            if(fabsf(m)>.96f)continue;
            float along=(u*e.x+v*e.y)/len;
            float w=fminf(1.f,fminf(along+.5f,len+.5f-along));
            if(w<=0)continue;
            int id=y*s+x;
            bool target=sdf[id]<0.f;
            bool visible=zbuf[id]!=0;
            float margin=.065f-.05f*sharpen-.012f*robust-.002f*refine;
            if(visible==target && fabsf(m)>margin)continue;
            float t=fmaxf(0.f,fminf(1.f,along/len));
            P p=a+e*t;
            if(p.x<2.f||p.y<2.f||p.x>=s-3.f||p.y>=s-3.f)continue;
            int outside=int(p.y+.5f+1.f*ny)*s+int(p.x+.5f+1.f*nx);
            float gate=1.f;
            if(zbuf[outside]){
                if(sharpen<=0.f)continue;
                int next=int(p.y+.5f+1.6f*ny)*s+int(p.x+.5f+1.6f*nx);
                if(zbuf[next]&&visible)continue;
                gate*=sharpen*.55f;
            }
            if(visible && __uint_as_float(zbuf[id])>p.z+2051.f){
                if(sharpen<=0.f||__uint_as_float(zbuf[id])>p.z+2054.f)continue;
                gate*=sharpen*.55f;
            }
            if((m>.015f && visible)||(m<-.015f&&!visible))continue;
            float err=target? -fmaxf(0.f,m+margin):fmaxf(0.f,margin-m);
            float push=fine*w*err*2.7f*gate/(.35f-.30f*sharpen+fabsf(m));
            // In the final pass discount the persistent outliers that would
            // otherwise displace many already correct pixels. The evaluation
            // still counts every missed and every extraneous pixel.
            if(robust>0.f){
                float scale=.115f-.085f*robust;
                float nearby=2.f*scale/(scale+fabsf(m));
                push*=1.f+robust*(nearby-1.f);
            }
            if(refine>0.f){
                // Focus the last step on near-centre crossings. The broad
                // distance term must not dislodge already correct samples.
                float radius=.14f-.125f*refine;
                float z=m/radius;
                push*=(1.f-refine)+refine*1.7f/(1.f+z*z);
            }
            l+=push*(1-t);r+=push*t;
        }
    }
    const float* c=cams+12*blockIdx.y;
    P normal={nx*c[0]+ny*c[4],nx*c[1]+ny*c[5],nx*c[2]+ny*c[6]};
    if(importance)normal=normal*importance[j];
    if(l!=0)add(grad+edges[0],normal*l);
    if(r!=0)add(grad+edges[1],normal*r);
}

extern "C" __global__ void contour(const P* uv,const int* edges,const float* cams,
    const unsigned* zbuf,const float* sdf,P* grad,int n,int ne,int s,float limit,float fine) {
    contour_force(uv,edges,cams,zbuf,sdf,grad,n,ne,s,limit,fine,nullptr);
}

extern "C" __global__ void contour_priority(const P* uv,const int* edges,const float* cams,
    const unsigned* zbuf,const float* sdf,P* grad,int n,int ne,int s,float limit,float fine,const float* importance) {
    contour_force(uv,edges,cams,zbuf,sdf,grad,n,ne,s,limit,fine,importance);
}

// Write the UV of the closest triangle at each actual sprite sample.
extern "C" __global__ void atlas_coords(const P* pts,const int* faces,const unsigned* zbuf,
                                        const float* tex,float* coords,int n,int nf,int s) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=nf)return;
    int j=blockIdx.z*gridDim.y+blockIdx.y;
    pts+=j*n;zbuf+=j*s*s;coords+=j*s*s*2;faces+=i*3;
    P a=pts[faces[0]],b=pts[faces[1]],c=pts[faces[2]];
    float det=cross2(b-a,c-a);
    if(fabsf(det)<1e-8f)return;
    int x0=max(0,(int)ceilf(fminf(a.x,fminf(b.x,c.x))));
    int x1=min(s-1,(int)floorf(fmaxf(a.x,fmaxf(b.x,c.x))));
    int y0=max(0,(int)ceilf(fminf(a.y,fminf(b.y,c.y))));
    int y1=min(s-1,(int)floorf(fmaxf(a.y,fmaxf(b.y,c.y))));
    b=b-a;c=c-a;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        P q={x-a.x,y-a.y,0.f};
        float u=cross2(q,c)/det,v=cross2(b,q)/det;
        if(u< -1e-5f||v< -1e-5f||u+v>1.00001f)continue;
        float z=2048.f+a.z+u*b.z+v*c.z;
        if(zbuf[y*s+x]!=__float_as_uint(z))continue;
        for(int k=0;k<2;k++)
            coords[(y*s+x)*2+k]=(1-u-v)*tex[2*faces[0]+k]+u*tex[2*faces[1]+k]+v*tex[2*faces[2]+k];
    }
}

// Sparse triangle broad phase. Enumerate smaller neighbours from the larger
// bounding box so long faces need no padding in the per-cell lists.
__device__ float dp(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ P cp(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ P lo3(P a,P b){return {fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z)};}
__device__ P hi3(P a,P b){return {fmaxf(a.x,b.x),fmaxf(a.y,b.y),fmaxf(a.z,b.z)};}
__device__ int grid(float p){return (int)floorf(p*.25f);}
__device__ int bucket(int x,int y,int z,int bins){
    return ((x*73856093u)^(y*19349663u)^(z*83492791u))&(bins-1);
}
struct Box {P low,high,mid;float r;};
extern "C" __global__ void index_faces(const P* xyz,const int* faces,int* head,int* next,Box* boxes,
                                      int n,int nf,int bins) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=nf)return;
    int j=blockIdx.z;
    xyz+=j*n;head+=j*bins;faces+=i*3;
    P a=xyz[faces[0]],b=xyz[faces[1]],c=xyz[faces[2]];
    P low=lo3(a,lo3(b,c)),high=hi3(a,hi3(b,c)),mid=(low+high)*.5f;
    P extent=high-mid;
    int idx=bucket(grid(mid.x),grid(mid.y),grid(mid.z),bins);
    boxes[j*nf+i]={low,high,mid,fmaxf(extent.x,fmaxf(extent.y,extent.z))};
    next[j*nf+i]=atomicExch(head+idx,i);
}
__device__ bool piercing(P a,P b,P v,P u,P w){
    P e1=u-v,e2=w-v,d=b-a,h=cp(d,e2);
    float det=dp(e1,h);
    if(fabsf(det)<1e-8f)return false;
    P rel=a-v;
    float x=dp(rel,h)/det;
    if(x<0||x>1)return false;
    P q=cp(rel,e1);
    float y=dp(d,q)/det;
    if(y<0||x+y>1)return false;
    float t=dp(e2,q)/det;
    return t>0.f && t<1.f;
}
__device__ void test_pair(int i,int k,int j,Box box,const Box* boxes,const int* faces,
                          const P* xyz,int* rows,int* count,int size) {
    const int* left=faces+3*i;
    P a=xyz[left[0]],b=xyz[left[1]],c=xyz[left[2]];
    Box q=boxes[k];
    if(q.r>box.r||(q.r==box.r&&k>=i))return;
    if(q.low.x>box.high.x||q.low.y>box.high.y||q.low.z>box.high.z||
       box.low.x>q.high.x||box.low.y>q.high.y||box.low.z>q.high.z)return;
    const int* right=faces+3*k;
    bool shared=false;
    for(int u=0;u<3;u++)for(int v=0;v<3;v++)shared|=left[u]==right[v];
    if(shared)return;
    P d=xyz[right[0]],e=xyz[right[1]],f=xyz[right[2]];
    if(piercing(a,b,d,e,f)||piercing(b,c,d,e,f)||piercing(c,a,d,e,f)||
       piercing(d,e,a,b,c)||piercing(e,f,a,b,c)||piercing(f,d,a,b,c)){
        int at=atomicAdd(count,1);
        if(at<size){rows[at*3]=j;rows[at*3+1]=i;rows[at*3+2]=k;}
    }
}
extern "C" __global__ void crossings(const P* xyz,const int* faces,const int* head,const int* next,
                                    const Box* boxes,int* rows,int* count,int n,int nf,int bins,int size) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=nf)return;
    int j=blockIdx.z;
    xyz+=j*n;boxes+=j*nf;head+=j*bins;next+=j*nf;
    Box box=boxes[i];
    // A long thin face can cover more hash buckets than the whole mesh
    // has triangles. Compare it to every box once in that case.
    const float cells=(grid(box.high.x+box.r)-grid(box.low.x-box.r)+1.f)*
                      (grid(box.high.y+box.r)-grid(box.low.y-box.r)+1.f)*
                      (grid(box.high.z+box.r)-grid(box.low.z-box.r)+1.f);
    if(cells>nf){
        for(int k=0;k<nf;k++)test_pair(i,k,j,box,boxes,faces,xyz,rows,count,size);
        return;
    }
    for(int z=grid(box.low.z-box.r);z<=grid(box.high.z+box.r);z++)
    for(int y=grid(box.low.y-box.r);y<=grid(box.high.y+box.r);y++)
    for(int x=grid(box.low.x-box.r);x<=grid(box.high.x+box.r);x++){
        int idx=bucket(x,y,z,bins);
        for(int k=head[idx];k>=0;k=next[k]){
            Box q=boxes[k];
            if(grid(q.mid.x)!=x||grid(q.mid.y)!=y||grid(q.mid.z)!=z)continue;
            test_pair(i,k,j,box,boxes,faces,xyz,rows,count,size);
        }
    }
}

// Exact distance to the opposite class inside a radius of eight. At larger
// distances the optimisation force has already reached its upper bound.
extern "C" __global__ void distance_rows(const int* mask,int* rows,int s) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=s*s)return;
    const int j=i+blockIdx.y*s*s;
    int x=i%s;
    int off=8,on=8;
    for(int k=-min(x,7);k<=min(s-1-x,7);++k) {
        if(mask[j+k]>127)on=min(on,abs(k));
        else off=min(off,abs(k));
    }
    rows[j]=off*256+on;
}
extern "C" __global__ void distance_cols(const int* rows,float* dest,int s) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=s*s)return;
    const int j=i+blockIdx.y*s*s;
    int y=i/s;
    bool inside=(rows[j]&255)==0;
    int best=64;
    for(int k=-min(y,7);k<=min(s-1-y,7);++k) {
        int val=rows[j+k*s];
        int dx=inside?val>>8:val&255;
        best=min(best,k*k+dx*dx);
    }
    dest[j]=(inside?-1.f:1.f)*(sqrtf((float)best)-.5f);
}
// Source consistency diagnostic. A warp group searches along the source ray
// and keeps its best possible support from all the OTHER original alpha masks.
extern "C" __global__ void ray_conflict(const int* rays,const float* cams,const int* masks,
    int* conflicts,int n,int s,int radius,int angles) {
    int index=blockIdx.x;
    if(index>=n)return;
    const int* ray=rays+index*3;
    int d=ray[0];
    const float* b=cams+12*d;
    float x=ray[2]-b[3],y=ray[1]-b[7];
    P base={b[0]*x+b[4]*y,b[1]*x+b[5]*y,b[2]*x+b[6]*y};
    int best=angles;
    for(int z=threadIdx.x-radius;z<=radius;z+=blockDim.x){
        P world=base+P{b[8],b[9],b[10]}*(float)z;
        int misses=0;
        for(int i=1;i<angles;i++) {
            int v=(d+i)%angles;
            const float* c=cams+12*v;
            int u=(int)floorf(dotp(world,c)+.5f);
            int w=(int)floorf(dotp(world,c+4)+.5f);
            if(u<0||u>=s||w<0||w>=s||!masks[(v*s+w)*s+u])misses++;
            if(misses>=best)break;
        }
        best=min(best,misses);
    }
    __shared__ int values[128];
    int i=threadIdx.x;
    values[i]=best;
    __syncthreads();
    for(int k=64;k;k/=2) {
        if(i<k)values[i]=min(values[i],values[i+k]);
        __syncthreads();
    }
    if(!i)conflicts[index]=values[0];
}

// For a pixel whose coverage changed, mark every contributing face in
// the pose where that pixel was covered. Marks refer to actual raster samples.
extern "C" __global__ void coverage_changes(const P* uv,const int* faces,
    const unsigned* covered,const unsigned* other,const float* sdf,
    int* changes,int n,int nf,int s,int new_pose) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=nf)return;
    int j=blockIdx.z*gridDim.y+blockIdx.y;
    uv+=j*n;
    covered+=j*s*s;
    other+=j*s*s;
    sdf+=j*s*s;
    faces+=i*3;
    changes+=blockIdx.z*n;
    int mask=0;
    P a=uv[faces[0]],b=uv[faces[1]],c=uv[faces[2]];
    float det=cross2(b-a,c-a);
    if(fabsf(det)<1e-8f)return;
    int x0=max(0,(int)ceilf(fminf(a.x,fminf(b.x,c.x))));
    int x1=min(s-1,(int)floorf(fmaxf(a.x,fmaxf(b.x,c.x))));
    int y0=max(0,(int)ceilf(fminf(a.y,fminf(b.y,c.y))));
    int y1=min(s-1,(int)floorf(fmaxf(a.y,fmaxf(b.y,c.y))));
    b=b-a;c=c-a;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        int pixel=y*s+x;
        if(!covered[pixel]||other[pixel]) continue;
        P q={x-a.x,y-a.y,0.f};
        float u=cross2(q,c)/det,v=cross2(b,q)/det;
        if(u>=-1e-5f&&v>=-1e-5f&&u+v<=1.00001f)
            mask|=((sdf[pixel]<0.f)==(new_pose!=0))?1:2;
    }
    if(mask){
        atomicOr(changes+faces[0],mask);
        atomicOr(changes+faces[1],mask);
        atomicOr(changes+faces[2],mask);
    }
}

// Differentiate a single atlas through two adjacent bilinear footprints.
// Each observation has at most one neighbour on each side in the same camera.
struct Footprint {
    int ij[4];
    float w[4];
    __device__ Footprint(const float* ray,int s) {
        float a=fminf(s-1.f,fmaxf(0.f,ray[0]*(s-1.f)));
        float b=fminf(s-1.f,fmaxf(0.f,ray[1]*(s-1.f)));
        int x=min((int)a,s-2),y=min((int)b,s-2);
        a-=x;b-=y;
        ij[0]=x+s*y;ij[1]=ij[0]+1;ij[2]=ij[0]+s;ij[3]=ij[2]+1;
        w[0]=(1.f-a)*(1.f-b);w[1]=a*(1.f-b);w[2]=b*(1.f-a);w[3]=a*b;
    }
};
extern "C" __global__ void phase_colour_error(const float* rays,const P* atlas,P* errors,int n,int s) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const float* ray=rays+5LL*i;
    Footprint f(ray,s);
    P err={ray[2],ray[3],ray[4]};
    for(int j=0;j<4;j++)err=err-atlas[f.ij[j]]*f.w[j];
    errors[i]=err;
}

__device__ void robust_colour(P e,float inv,float importance,float bound,P& force,P& count) {
    float x=importance*rsqrtf(1.f+inv*e.x*e.x);
    float y=importance*rsqrtf(1.f+inv*e.y*e.y);
    float z=importance*rsqrtf(1.f+inv*e.z*e.z);
    force=force+P{x*e.x,y*e.y,z*e.z};
    count=count+P{x,y,z}*bound;
}
extern "C" __global__ void phase_colour_step(const float* rays,const int* links,const P* errors,
      P* grad,P* count,int n,int s,float scale,float weight) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    Footprint f(rays+5LL*i,s);
    P move={0.f,0.f,0.f},size={0.f,0.f,0.f};
    float inv=1.f/(scale*scale);
    P err=errors[i];
    robust_colour(err,inv,1.f,1.f,move,size);
    for(int k=0;k<2;k++){
        int j=links[2LL*i+k];
        // The two temporal footprints have a combined L1 weight of at most two.
        if(j>=0 && j<n)robust_colour(err-errors[j],inv,weight,2.f,move,size);
    }
    for(int k=0;k<4;k++){
        if(f.w[k]==0.f)continue;
        add(grad+f.ij[k],move*f.w[k]);
        add(count+f.ij[k],size*f.w[k]);
    }
}
