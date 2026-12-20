// Coefficientwise positivity tests for the Potts Hessians.
#include <algorithm>
#include <array>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <limits>
#include <cstdint>
#include <cstring>
using std::array;using std::vector;
constexpr int N=55,M=37,U=N+M,W=8,C=22,L=C*C;
using I=int64_t;
using Count=uint64_t;
struct Sym{
    double x,y,z;
    Sym operator+(const Sym& a)const{return {x+a.x,y+a.y,z+a.z};}
    Sym operator*(double t)const{return {x*t,y*t,z*t};}
};
struct Base{
    double a,b;
    Base operator*(const Base& c)const{return {a*c.a,b*c.b};}
    Sym operator*(const Sym& c)const{return {a*a*c.x,a*b*c.y,b*b*c.z};}
};
void ck(bool b,const char* msg){if(!b){std::fprintf(stderr,"matrix check: %s\n",msg);std::exit(1);}}
template<class T> void get(FILE* f,T& a){ck(std::fread(&a,sizeof(T),1,f)==1,"short read");}
FILE* openr(const char* a){FILE* f=std::fopen(a,"rb");ck(f,"open input");return f;}
double uval(FILE* f){I v;get(f,v);ck(v>=0&&v<=(I(1)<<52),"fraction");return double(v)*0x1p-52;}
struct Hull{
    double x,y0,y1,z;
    void reset(){x=y0=z=1.e8;y1=-1.e8;}
    void add(Sym a){x=std::min(x,a.x);z=std::min(z,a.z);y0=std::min(y0,a.y);y1=std::max(y1,a.y);}
    Hull scaled(Base s)const{return {x*s.a*s.a,y0*s.a*s.b,y1*s.a*s.b,z*s.b*s.b};}
    void include(Hull a){x=std::min(x,a.x);z=std::min(z,a.z);y0=std::min(y0,a.y0);y1=std::max(y1,a.y1);}
};
constexpr double cushion=1.000000001;
bool pd(double x,double y,double z,double r) {
    return x>r&&z>r&&(x-r)*(z-r)>cushion*(y+r)*(y+r);
}
bool ok(Sym a,double r){return pd(a.x,std::abs(a.y),a.z,r);}
bool covers(Hull a,Hull b,double r) {
    return pd(a.x+b.x,std::max(std::abs(a.y0+b.y0),std::abs(a.y1+b.y1)),a.z+b.z,r);
}
bool covers(Sym a,Hull b,double r) {
    return pd(a.x+b.x,std::max(std::abs(a.y+b.y0),std::abs(a.y+b.y1)),a.z+b.z,r);
}
struct Bad{
    double val=1.e18;
    Sym mat={};
    int sr=0,j=0,i=0,gr=0,k=0,m=0,extra=0;
    void save(Sym p,int r,int y,int a,int g,int b,int t,int h){
        const double w=.5*(p.x+p.z-std::hypot(p.x-p.z,2*p.y));
        if(w<val){val=w;mat=p;sr=r;j=y;i=a;gr=g;k=b;m=t;extra=h;}
    }
};
struct Tally{
 Count diag=0,group=0,tri=0,rect=0,part=0;
};
template<int D>
struct Block{
    double q[D][W];
    using Tile=array<array<Sym,L>,W>;
    // Four independent rows times eight normals.
    void calc(const double* a,int stride,Tile& output)const{
        alignas(64) double tmp[L*3][W];
        for(int r=0;r<3*L;r+=4){
            double z[4][W]={};
            for(int j=0;j<D;j++){
                for(int k=0;k<4;k++)for(int b=0;b<W;b++)z[k][b]+=a[(r+k)*stride+j]*q[j][b];
            }
            for(int k=0;k<4;k++)std::copy_n(z[k],W,tmp[r+k]);
        }
        for(int r=0;r<L;r++)for(int b=0;b<W;b++)output[b][r]={tmp[3*r][b],tmp[3*r+1][b],tmp[3*r+2][b]};
    }
    double read(FILE* f,int j) {
        double s=0;
        for(int i=0;i<D;i++){I v;get(f,v);double z=double(v)*0x1p-48;q[i][j]=z;s+=std::abs(z);}
        ck(s<=129,"weight norm");return s;
    }
};
struct Weights{
    Block<N> B;
    Block<U> G[2];
    double norm[W],s[2][W],total[2][W];
};
struct Chart{
    int R,Y,J,H,n,end,skip,critical;
    double step[32][2],tt[2];
    vector<Base> scale;
    vector<Weights> w;
    Chart(FILE* f) {
        get(f,R);get(f,Y);get(f,J);get(f,H);get(f,n);get(f,end);get(f,skip);get(f,critical);
        ck(R>J&&R<=512&&Y>=H&&H>=1&&J>=1&&J<=32&&n>=1&&n<=1500&&skip>=0&&skip<32,"chart");
        for(int i=0;i<J;i++)for(double& t:step[i])t=uval(f);
        for(double& x:tt)x=uval(f);
        scale.resize(R*Y);
        for(auto& s:scale){s.a=uval(f);s.b=uval(f);}
        w.resize((n+W-1)/W);
        for(int i=0;i<n;i++){
            auto& v=w[i/W];int j=i%W;
            v.norm[j]=v.B.read(f,j);
            for(int k=0;k<2;k++) {
                v.s[k][j]=uval(f);
                v.total[k][j]=v.norm[j]*v.s[k][j]+v.G[k].read(f,j);
                ck(v.total[k][j]<129.,"total norm");
            }
        }
        ck(std::getc(f)==EOF,"trailing data");
    }
};
struct Grid {
    FILE *f;
    int ny,width;
    bool shifted;
    Grid(const char* fn,int y,int size,bool first):f(openr(fn)),ny(y),width(size),shifted(first){}
    ~Grid(){std::fclose(f);}
    int read(int i,int j,vector<double>& out){
        int cols=width+((shifted&&i==0)?N:0);
        Count pos=(Count(i)*ny+j)*width+(shifted?(i==0?j:ny)*N:0);
        out.resize(3*L*cols);
        ck(std::fseek(f,long(pos*3*L*8),SEEK_SET)==0,"grid seek");
        ck(std::fread(out.data(),8,out.size(),f)==out.size(),"grid input");
        for(double x:out)ck(std::abs(x)<128.,"ordinate range");
        return cols;
    }
};
struct Past{
    // A full radial row in its native basis.
    Sym g[C];
    Hull env;
    void set(const Sym* a){
        env.reset();
        for(int i=0;i<C;i++){g[i]=a[i];env.add(g[i]);}
    }
};
struct Bundle{
    vector<Past> history;
    array<Hull,C> agg;
    void init(int nr){history.resize(nr*C);for(auto& a:agg)a.reset();}
};
static double guard(double norm){return norm*2.2e-7+4.e-10;}
void triangle(Tally& count,Bad& bad,int r,int y,double s,const Sym* a,const Sym* b,
              Base scale,const double* th,double slack,int extra,double mul) {
    Sym x[C],z[C];
    Hull p,q;p.reset();q.reset();
    for(int i=0;i<C;i++){
        x[i]=a[i]*s;z[i]=(scale*b[i])*mul;
        p.add(x[i]);q.add(z[i]);
    }
    count.group++;
    if(covers(p,q,slack))return;
    count.tri++;
    for(int i=0;i<C;i++){
        const Sym m=x[i]+z[i];if(!ok(m,slack))bad.save(m,r,y,i,r,i,0,extra);
    }
    for(int side=0;side<2;side++){
        const double t=th[side];Sym a0[C];std::copy_n(z,C,a0);
        for(int j=1;j<C;j++) {
            for(int i=0;i<C-j;i++){
                a0[i]=a0[i]*(1.-t)+a0[i+1]*t;
                const int k=side?i+j:i;
                Sym m=x[k]+a0[i];
                if(!ok(m,slack))bad.save(m,r,y,k,r,i,j,extra);
            }
        }
    }
}
void tail(Tally& count,Bad& bad,int r,int y,int J,bool endpoint,double s,const Sym* a,
          const Sym* b,Bundle& past,const Base* scale,double slack){
    const int row=endpoint?r-J:0;
    if(endpoint){
        past.agg[y]=past.agg[y].scaled(scale[r]);
        past.history[(row+1)*C+y].set(b);
    }
    else if(r==J)past.history[y].set(b);
    Hull cur=endpoint?past.agg[y]:past.history[y].env.scaled(scale[r]);
    Hull m;m.reset();for(int j=0;j<C;j++)m.add(a[j]*s);
    Hull full=cur;
    if(endpoint){
        full.include(past.history[(row+1)*C+y].env);
        past.agg[y]=full;
    }
    count.group++;
    if(covers(m,full,slack))return;
    count.part++;
    for(int j=0;j<C;j++){
        int i=endpoint&&r<32?C-1-j:j;
        if(endpoint)cur.add(b[i]);
        Sym x=a[i]*s;
        if(covers(x,cur,slack))continue;
        Base h=endpoint?Base{1.,1.}:scale[r];
        for(int t=endpoint?row+1:0;t>=0;t--){
            const Past& v=past.history[t*C+y];
            if(!covers(x,v.env.scaled(h),slack)){
                count.rect++;
                int n=(endpoint&&t==row+1)?j+1:C;
                for(int u=0;u<n;u++){
                    int k=endpoint&&t==row+1&&r<32?C-1-u:u;
                    Sym y0=x+(h*v.g[k]);
                    if(!ok(y0,slack))bad.save(y0,r,y,i,J+t,k,0,0);
                }
            }
            if(t&&endpoint)h=h*scale[J+t-1];
        }
    }
}
struct Work{
    Chart& h;
    Tally count;
    vector<Bundle> hist;
    using Tile=Block<N>::Tile;
    Tile A,B[2],E,Q;
    vector<Bad> bad;
    vector<double> a,b;
    int failures=0;
    Work(Chart& k):h(k),hist(2*k.n),bad(3*k.n){}
    void tile(int j,int r,int ac,int bc,bool fixed){
        const int yo=fixed?C-1:0;
        for(int top=0;top<h.n;top+=W){
            const auto& w=h.w[top/W];
            w.B.calc(a.data(),ac,A);
            if(r<=h.J||h.end)for(int side=0;side<2;side++)w.G[side].calc(b.data(),bc,B[side]);
            if(h.critical&&top==0&&r==0){
                w.B.calc(a.data()+N,ac,E);w.B.calc(b.data()+U,bc,Q);
            }
            for(int m=0;m<W&&top+m<h.n;m++){
                int n=top+m;
                auto& t=bad[3*n];
                double delta=guard(w.norm[m]);
                const Sym* u=A[m].data();count.diag+=L;
                for(int i=0;i<L;i++)if(!ok(u[i],delta))t.save(u[i],r,i/C,i%C,-1,0,0,0);
                for(int side=0;side<2;side++){
                    Bad& e=bad[3*n+1+side];
                    double z=guard(w.total[side][m]);
                    const Sym* g=B[side][m].data();
                    double s=w.s[side][m];
                    if(r<h.J)for(int y=0;y<C;y++){
                        int k=(fixed?yo:y)*C;
                        if(h.critical&&r==0&&n==0&&side==0) {
                            for(int l=0;l<2;l++)triangle(count,e,r,y,1.,E[m].data()+y*C,Q[m].data()+k,
                              h.scale[j*h.R+r],h.step[r],guard(2.*w.norm[m]),l+1,-h.tt[l]);
                        } else triangle(count,e,r,y,s,u+y*C,g+k,h.scale[j*h.R+r],h.step[r],z,0,1.);
                    }
                    else for(int y=0;y<C;y++)tail(count,e,r,y,h.J,h.end,s,u+y*C,g+(fixed?yo:y)*C,
                                    hist[2*n+side],h.scale.data()+j*h.R,z);
                }
            }
        }
    }
    void prime(int cols){
        for(int top=0;top<h.n;top+=W){
            auto& w=h.w[top/W];
            for(int side=0;side<2;side++){
                w.G[side].calc(b.data(),cols,B[side]);
                for(int m=0;m<W&&top+m<h.n;m++){
                    auto& p=hist[2*(top+m)+side];
                    for(int y=0;y<C;y++){
                        p.history[y].set(B[side][m].data()+C*y);
                        p.agg[y]=p.history[y].env;
                    }
                }
            }
        }
    }
    void report(int j){
        for(int t=0;t<int(bad.size());t++){
            Bad& v=bad[t];if(v.val>=1.e15)continue;
            failures++;
            std::printf("bad %d %d %d %d %d %d %d %d %d %.12g %.12g %.12g %.12g\n",t,j,v.sr,v.j,v.i,v.gr,v.k,v.m,v.extra,v.val,v.mat.x,v.mat.y,v.mat.z);
        }
        std::fill(bad.begin(),bad.end(),Bad{});
    }
};
int main(int argc,char**argv) {
    ck(argc==4||argc==5,"compare WEIGHTS PLUS MINUS [TAIL]");
    ck(std::numeric_limits<double>::is_iec559&&std::numeric_limits<double>::digits==53,"need binary64");
    FILE* input=openr(argv[1]);Chart h(input);std::fclose(input);
    ck((argc==5)==bool(h.end),"type");
    Grid pos(argv[2],h.Y,N,true),neg(argv[3],h.H,U,true);
    Grid extra(argc==5?argv[4]:argv[2],h.Y,U,false);
    auto tic=std::chrono::steady_clock::now();
    Work p(h);
    for(int j=0;j<h.Y;j++){
        for(auto& t:p.hist)t.init(h.end?h.R-h.J+1:1);
        int bc=0;
        for(int i=0;i<h.R;i++){
            int ac=pos.read(i,j,p.a);
            if(i<h.J||(!h.end&&i==h.J))bc=neg.read(i,std::min(j,h.H-1),p.b);
            if(h.end&&i>=h.J){
                if(i==h.J)p.prime(extra.read(i-1-h.skip,j,p.b));
                bc=extra.read(i-h.skip,j,p.b);
            }
            p.tile(j,i,ac,bc,j>=h.H);
        }
        p.report(j);
        if(j%12==11||j+1==h.Y){
            std::fflush(stdout);
            std::fprintf(stderr,"%d/%d tiles, %d failures %.2f s\n",j+1,h.Y,p.failures,
                std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count());
        }
    }
    const Tally& t=p.count;
    std::printf("bands %d, B %llu groups %llu triangles %llu partial %llu rectangular %llu\n",h.n,
       (unsigned long long)t.diag,(unsigned long long)t.group,(unsigned long long)t.tri,(unsigned long long)t.part,(unsigned long long)t.rect);
    return p.failures?1:0;
}
