// Preserve lengths and the orientation of the surface at keys and control poses.
// The last pass is always an independent high-rate check of the actual rig.
__device__ void contribute(P* sum,int* hits,int i,P v) {
    add(sum+i,v);
    atomicAdd(hits+i,1);
}
__device__ void preserve_edge(int a,int b,const P* reference,const P* retained,const P* trial,
    const int* movable,P* delta,int* votes,float stretch,float smooth) {
    int ma=movable[a],mb=movable[b];
    P e=reference[b]-reference[a],r=retained[b]-retained[a],t=trial[b]-trial[a];
    if(ma+mb){
        float len=sqrtf(dp(e,e)),old=sqrtf(dp(r,r)),now=sqrtf(dp(t,t));
        float low=fminf(len*(1-stretch),old),high=fmaxf(len*(1+stretch),old);
        low=fmaxf(low,old*.75f);
        high=fminf(high,old*1.25f);
        float shift=fminf(high,fmaxf(low,now))-now;
        if(shift!=0.f){
            P d=t*(shift/(fmaxf(now,1e-8f)*(ma+mb)));
            if(ma)contribute(delta,votes,a,d*(-1.f));
            if(mb)contribute(delta,votes,b,d);
        }
        if(smooth>0.f){
            if(ma)add(delta+a,(t-r)*smooth);
            if(mb)add(delta+b,(r-t)*smooth);
        }
    }
}
extern "C" __global__ void fit_metric(const P* reference,const P* retained,const P* trial,
    const int* faces,const int* movable,P* delta,int* votes,int n,int nf,int rest,
    float stretch,float area,float smooth) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=nf)return;
    const int* f=faces+3*k;
    int a=f[0],b=f[1],c=f[2];
    int i=blockIdx.z*n;
    reference+=rest?0:i;
    retained+=i;trial+=i;delta+=i;votes+=i;
    int ma=movable[a],mb=movable[b],mc=movable[c];
    if(ma+mb+mc==0)return;
    // In a consistently wound closed surface each directed edge occurs once.
    P e=reference[b]-reference[a],r=retained[b]-retained[a],t=trial[b]-trial[a];
    if(a<b)preserve_edge(a,b,reference,retained,trial,movable,delta,votes,stretch,smooth);
    if(b<c)preserve_edge(b,c,reference,retained,trial,movable,delta,votes,stretch,smooth);
    if(c<a)preserve_edge(c,a,reference,retained,trial,movable,delta,votes,stretch,smooth);
    P normal=cp(e,reference[c]-reference[a]);
    float size=dp(normal,normal);
    P old=cp(r,retained[c]-retained[a]);
    P current=cp(t,trial[c]-trial[a]);
    float limit=fminf(area*size,dp(old,normal));
    float diff=limit-dp(current,normal);
    if(diff>0.f){
        P db=cp(trial[c]-trial[a],normal);
        P dc=cp(normal,t);
        P da=(db+dc)*(-1.f);
        float d=diff/fmaxf(1e-20f,ma*dp(da,da)+mb*dp(db,db)+mc*dp(dc,dc));
        if(ma)contribute(delta,votes,a,da*d);
        if(mb)contribute(delta,votes,b,db*d);
        if(mc)contribute(delta,votes,c,dc*d);
    }
}