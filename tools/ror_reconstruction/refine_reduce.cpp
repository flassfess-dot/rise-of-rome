// Topology-preserving edge contraction for closed triangle surfaces.
// A collapse must pass the link test and preserve all surviving face orientations.
#include <algorithm>
#include <array>
#include <vector>
#include <queue>
#include <cmath>
#include <cstdint>

struct V {
    double x,y,z;
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(double s) const {return {x*s,y*s,z*s};}
    double dot(V a) const {return x*a.x+y*a.y+z*a.z;}
    V cross(V a) const {return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
    double sq() const {return dot(*this);}
};
struct Quad {
    double a[10] = {};
    void add(double w,V n, double t) {
        double vec[]={n.x,n.y,n.z,t};
        int k=0;
        for(int i=0;i<4;i++) for(int j=i;j<4;j++) a[k++]+=w*vec[i]*vec[j];
    }
    Quad operator+(const Quad& q) const {
        Quad r;
        for(int k=0;k<10;k++) r.a[k]=a[k]+q.a[k];
        return r;
    }
    double cost(V p) const {
        double x=p.x,y=p.y,z=p.z;
        return x*(x*a[0]+2*(y*a[1]+z*a[2]+a[3]))+y*(y*a[4]+2*(z*a[5]+a[6]))
               +z*(z*a[7]+2*a[8])+a[9];
    }
};
using Face=std::array<int,3>;
struct Choice {
    double cost;
    int a,b;
    bool operator<(const Choice& c)const {return cost>c.cost;}
};
struct Node {
    V p;
    Quad q;
    std::vector<int> faces;
    bool dirty=false;
};
extern "C" __declspec(dllexport)
int simplify(V* vertices,Face* triangles,int nv,int nf,int target) {
    std::vector<Node> nodes(nv);
    for(int i=0;i<nv;i++) nodes[i].p=vertices[i];
    for(int i=0;i<nf;i++){
        Face t=triangles[i];
        V p=vertices[t[0]], n=(vertices[t[1]]-p).cross(vertices[t[2]]-p);
        double length=std::sqrt(n.sq());
        n=n*(1/std::max(1e-14,length));
        for(int id:t) {
            nodes[id].faces.push_back(i);
            nodes[id].q.add(std::max(.01,length),n,-p.dot(n));
        }
    }
    // A constrained optimum along the edge stays on the local surface patch.
    auto candidate=[&](int a,int b,V &p){
        V x=nodes[a].p,y=nodes[b].p;
        Quad q=nodes[a].q+nodes[b].q;
        double l=q.cost(x),r=q.cost(y),m=q.cost((x+y)*.5);
        double d=4*(l+r-2*m);
        double t=d>1e-12 ? std::max(0.,std::min(1.,.5+(l-r)/d)) : .5;
        p=x*(1-t)+y*t;
        return std::max(0.,q.cost(p))+.008*(x-y).sq();
    };
    int left=nf;
    // Each pass contracts a sorted independent set. Never contract adjacent
    // faces in the same pass, so all costs and link tests are current.
    std::vector<Choice> choices;
    std::vector<int> seen(nv,-1);
    for(int pass=0; pass<160 && left>target; ++pass){
        choices.clear();
        for(auto& node:nodes)node.dirty=false;
        for(int i=0;i<nf;i++){
            Face t=triangles[i];
            if(t[0]<0)continue;
            for(int j=0;j<3;j++){
                int a=t[j],b=t[(j+1)%3];
                if(a>b)continue;
                V p;
                choices.push_back({candidate(a,b,p),a,b});
            }
        }
        std::sort(choices.begin(),choices.end(),[](Choice a,Choice b){return a.cost<b.cost;});
        int before=left;
        for(Choice pair:choices) {
            int a=pair.a,b=pair.b;
            if(nodes[a].dirty || nodes[b].dirty)continue;
            V p;candidate(a,b,p);
            auto& A=nodes[a];auto& B=nodes[b];
            if(A.faces.size()<3||B.faces.size()<3||(A.faces.size()==3&&B.faces.size()==3))continue;
            for(int i:A.faces) for(int id:triangles[i]) seen[id]=a;
            int common=0;
            for(int i:B.faces) for(int id:triangles[i])
                if(id!=a&&id!=b&&seen[id]==a){seen[id]=-1;common++;}
            for(int i:A.faces) for(int id:triangles[i]) seen[id]=-1;
            if(common!=2)continue;
            bool ok=true;
            int adjacent=0;
            for(int k:{a,b})for(int i:nodes[k].faces){
                Face t=triangles[i];
                int j=t[0]==k?0:(t[1]==k?1:2);
                int x=t[(j+1)%3],y=t[(j+2)%3];
                if(x==a||x==b||y==a||y==b){adjacent++;continue;}
                V q=nodes[x].p,edge=nodes[y].p-q;
                V oldN=edge.cross(nodes[k].p-q),newN=edge.cross(p-q);
                if(newN.sq()<1e-14 || newN.dot(oldN)<.35*std::sqrt(newN.sq()*oldN.sq()))ok=false;
            }
            if(!ok||adjacent!=4)continue;
            A.p=p;A.q=A.q+B.q;
            for(int i:A.faces) for(int id:triangles[i]) nodes[id].dirty=true;
            for(int i:B.faces) for(int id:triangles[i]) nodes[id].dirty=true;
            for(int i:B.faces){
                Face &t=triangles[i];
                if(t[0]==a||t[1]==a||t[2]==a){
                    for(int id:t)if(id!=b){
                        auto& f=nodes[id].faces;
                        f.erase(std::remove(f.begin(),f.end(),i),f.end());
                    }
                    t[0]=-1; left--;
                }else {
                    for(int &id:t)if(id==b)id=a;
                    A.faces.push_back(i);
                }
            }
            B.faces.clear();
            if(left<=target)break;
        }
        if(left==before)break;
    }
    for(int i=0;i<nv;i++)vertices[i]=nodes[i].p;
    return left;
}