// Fixed point, tensor Bernstein interpolation of four-state likelihood moments.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <chrono>

using I=__int128;
using U=unsigned __int128;
using L=std::uint64_t;
constexpr int N=19,S=106,K=31;
constexpr I u=I(1)<<S;
static_assert((I(-3)>>1)==-2);
static void check(bool x,const char* what) {
    if(!x) { std::fprintf(stderr,"coloring grid error: %s\n",what);std::exit(1); }
}
template<class T> static void read(FILE *f,T &v) {
    check(std::fread(&v,sizeof(v),1,f)==1,"read");
}
// floor(x*y/2^106). All operands and partial sums fit signed 128 bits
// except the low-low product, evaluated as unsigned.
static inline I mul(I x,I y) {
    I a=x>>64,b=y>>64;
    L c=static_cast<L>(x),d=static_cast<L>(y);
    I low=I((U(c)*d)>>64)+a*d+b*c;
    return (a*b)*(I(1)<<(128-S))+(low>>(S-64));
}
struct Point {I v,g,h,x,y;};
static inline Point combine(Point a,Point b) {
    return {mul(a.v,b.v),mul(a.g,b.g),mul(a.h,b.h),
            mul(a.x,b.x)-mul(a.y,b.y),mul(a.x,b.y)+mul(a.y,b.x)};
}
constexpr Point unit{u,u,u,u,0};
struct Coeff {
    I odd[58],e[26];
    Coeff(){
        for(int j=0;j<58;j++)odd[j]=u/(2*j+1);
        e[0]=u;
        for(int j=1;j<26;j++)e[j]=e[j-1]/j;
    }
    inline I exp(I a) const {
        I z=e[25];
        for(int j=24;j>=0;j--)z=e[j]+mul(z,a);
        return z;
    }
    Point at(I a,I b) const {
        // Factors for ((1+a+b)/3). The arguments are stored in [0,1].
        I v=(u+a+b)/3;
        I r=u/2;
        for(int j=0;j<7;j++)r=mul(r,2*u-mul(r,u+v));
        I x=mul(u-v,r),s=mul(x,x);
        I t=odd[57];
        for(int j=56;j>=0;--j)t=odd[j]+mul(s,t);
        I q=-2*mul(x,t);
        I z=(7*q)/20,zz=-mul(z,z);
        I c=e[24],d=e[25];
        for(int j=11;j>=0;--j){c=e[j*2]+mul(c,zz);d=e[j*2+1]+mul(d,zz);}
        return {v,exp(q/4),exp(q/3),c,mul(z,d)};
    }
};
static void eval(const Point* a,I m,I* f) {
    // g is a fourth root, h a cube root. Pair list in reverse-complement order.
    I p[4];for(int i=0;i<4;i++)p[i]=mul(a[i].g,a[i].g);
    I full=mul(mul(a[0].g,a[1].g),mul(a[2].g,a[3].g));
    static constexpr int pair[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    I v[6],w[6],t[6],c[6],e[6];
    I v0=0,w0=0,w1=0,t0=0;
    for(int k=0;k<6;k++){
        int i=pair[k][0],j=pair[k][1],r=pair[5-k][0],s=pair[5-k][1];
        I g=mul(a[i].g,a[j].g);
        v[k]=mul(p[i],p[j]);w[k]=mul(g,p[r]+p[s]);
        t[k]=mul(mul(a[i].h,a[j].h),a[r].h+a[s].h);
        c[k]=mul(a[i].x,a[j].x)+mul(a[i].y,a[j].y);
        e[k]=2*mul(c[k],c[k])-u;
        v0+=v[k];w0+=mul(g,p[i]+p[j]);w1+=w[k];t0+=t[k];
    }
    f[0]=m-v0/6;f[1]=m-w0/12;f[2]=m-w1/12;f[3]=m-t0/12;f[4]=m-full;
    for(int z=1;z<=2;z++){
        I* b=z==1?c:e;
        I r0=0,r1=0,r2=0,r3=0,r4=0;
        for(int k=0;k<6;k++){
            r0+=mul(v[k],b[k]);r1+=mul(w[k],b[k]);r2+=mul(t[k],b[k]);r3+=b[k];
        }
        for(int k=0;k<3;k++)r4+=mul(b[k],b[5-k]);
        f[5*z]=m-r0/6;f[5*z+1]=m-r1/12;f[5*z+2]=m-r2/12;
        f[5*z+3]=m-mul(full,r3)/6;f[5*z+4]=m-mul(full,r4)/3;
    }
}
struct Grid {
    I weights[N][N];
    Coeff C;
    int size;
    std::vector<Point> p;
    std::vector<Point> prod,tri;
    std::vector<I> F;
    std::vector<double> result;
    Grid(FILE* file) {
        read(file,size);
        check(size>1&&size<=64,"size");
        read(file,weights);
        p.resize(size*N);
        for(auto &a:p)read(file,a);
        prod.resize(p.size()*p.size());
        tri.resize(prod.size());
        for(size_t i=0;i<p.size();i++)for(size_t j=0;j<p.size();j++){
            size_t t=i*p.size()+j;
            prod[t]=combine(p[i],p[j]);
            tri[t]=C.at(p[i].v,prod[t].v);
        }
        F.resize(N*N*N*K);result.resize(F.size());
    }
    inline I* row(int i,int j,int k){return &F[((i*N+j)*N+k)*K];}
    void pass(int stride) {
        // Keep an entire line in cache and rotate the coordinates in place.
        alignas(64) I line[N][K];
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            auto at=[&](int k){return stride==0?row(k,i,j):stride==1?row(i,k,j):row(i,j,k);};
            for(int k=0;k<N;k++)std::copy_n(at(k),K,line[k]);
            for(int k=0;k<N;k++){
                I* a=at(k);
                std::fill_n(a,K,0);
                for(int m=0;m<N;m++){
                    I w=weights[k][m];
                    if(!w)continue;
                    for(int l=0;l<K;l++)a[l]+=mul(w,line[m][l]);
                }
                for(int l=0;l<K;l++)check(-4*u<=a[l]&&a[l]<=4*u,"control");
            }
        }
    }
    void tile(int r,int s,int t){
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            int x=N*r+i,y=N*s+j;
            size_t xy=x*p.size()+y;
            for(int k=0;k<N;k++){
                int z=N*t+k;
                size_t yz=y*p.size()+z;
                Point v[4]={unit,p[x],prod[xy],combine(prod[xy],p[z])};
                Point w[4]={combine(p[x],tri[yz]),C.at(v[2].v,v[3].v),
                            C.at(v[1].v,v[3].v),tri[xy]};
                I m=(u+v[1].v+v[2].v+v[3].v)/4;
                I* a=row(i,j,k);
                eval(v,m,a);eval(w,m,a+15);a[30]=m;
                for(int l=0;l<K;l++)check(-4*u<=a[l]&&a[l]<=4*u,"moment");
            }
        }
        for(int axis=2;axis>=0;axis--)pass(axis);
        for(size_t j=0;j<F.size();j++)result[j]=double(F[j])/double(u);
        check(std::fwrite(result.data(),sizeof(double),F.size(),stdout)==F.size(),"write");
    }
};
int main(int argc,char** argv) {
    check(argc==2||argc==4,"arguments");
    FILE *file=std::fopen(argv[1],"rb");
    check(file,"open");
    Grid g(file);std::fclose(file);
    int n=g.size,lo=argc>2?std::atoi(argv[2]):1,hi=argc>2?std::atoi(argv[3]):n*n*n;
    check(1<=lo&&lo<hi&&hi<=n*n*n,"range");
    for(int k=lo;k<hi;k++)g.tile(k/(n*n),k/n%n,k%n);
    check(std::fflush(stdout)==0,"flush");
}
