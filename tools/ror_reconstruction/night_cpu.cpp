// Orthographic visual hull and unlit texture preview, no OpenGL or CUDA.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using byte = uint8_t;

extern "C" __declspec(dllexport)
void carve(const byte* masks, const float* cameras, int count, int side, int nx, int nz,
           float step, float bottom, int misses, byte* out) {
    for (int z=0; z<nz; ++z) {
        float pz = bottom + step*z;
        for (int y=0; y<nx; ++y) {
            float py = (y-(nx-1)*.5f)*step;
            for (int x=0; x<nx; ++x) {
                float px = (x-(nx-1)*.5f)*step;
                int left = misses;
                for (int i=0; i<count; ++i) {
                    auto b = cameras + 8*i;
                    int u = int(px*b[0]+py*b[1]+pz*b[2]+b[3]);
                    int v = int(px*b[4]+py*b[5]+pz*b[6]+b[7]);
                    if ((unsigned)u >= (unsigned)side || (unsigned)v >= (unsigned)side ||
                        masks[(i*side+v)*side+u] < 128) {
                        if (--left < 0) break;
                    }
                }
                out[(z*nx+y)*nx+x] = left >= 0;
            }
        }
    }
}

extern "C" __declspec(dllexport)
void draw(const float* xyz, const int* faces, int count, const float* uv,
          const byte* rgb, int size, byte* rgba, int side) {
    std::vector<float> z(side*side,-1e20f);
    for (int f=0; f<count; f++,faces+=3) {
        auto a=xyz+3*faces[0], b=xyz+3*faces[1], c=xyz+3*faces[2];
        float bx=b[0]-a[0], by=b[1]-a[1], cx=c[0]-a[0], cy=c[1]-a[1];
        float det=bx*cy-cx*by;
        if (std::abs(det)<1e-8f) continue;
        int x0=std::max(0,int(std::ceil(std::min({a[0],b[0],c[0]}))));
        int x1=std::min(side-1,int(std::max({a[0],b[0],c[0]})));
        int y0=std::max(0,int(std::ceil(std::min({a[1],b[1],c[1]}))));
        int y1=std::min(side-1,int(std::max({a[1],b[1],c[1]})));
        auto t=uv+2*faces[0], u=uv+2*faces[1], v=uv+2*faces[2];
        for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
            float l=((x-a[0])*cy-(y-a[1])*cx)/det;
            float m=((y-a[1])*bx-(x-a[0])*by)/det;
            float n=1-l-m;
            if (l<-.00001f || m<-.00001f || n<-.00001f) continue;
            float depth=n*a[2]+l*b[2]+m*c[2];
            int i=y*side+x;
            if (depth<=z[i]) continue;
            z[i]=depth;
            float s=std::max(0.f,std::min(float(size-1),(n*t[0]+l*u[0]+m*v[0])*(size-1)));
            float r=std::max(0.f,std::min(float(size-1),(n*t[1]+l*u[1]+m*v[1])*(size-1)));
            int ix=std::min(int(s),size-2), iy=std::min(int(r),size-2);
            float ds=s-ix, dr=r-iy;
            for (int k=0;k<3;k++) {
                auto p=rgb+3*(iy*size+ix)+k;
                float top=p[0]*(1-ds)+p[3]*ds;
                p+=size*3;
                rgba[i*4+k]=byte(top*(1-dr)+(p[0]*(1-ds)+p[3]*ds)*dr+.5f);
            }
            rgba[i*4+3]=255;
        }
    }
}