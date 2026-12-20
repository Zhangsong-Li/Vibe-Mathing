#include <algorithm>
#include <array>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <limits>
using std::vector;
using std::array;
using I=__int128;
using U=unsigned __int128;
using H=std::uint64_t;
constexpr int Q=114,M=37,N=55,C=22;
constexpr I one=I(1)<<Q;
constexpr int pick[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
void check(bool b,const char* msg){if(!b){std::fprintf(stderr,"check failed: %s\n",msg);std::exit(1);}}
template<class T> void in(FILE* f,T& z){check(std::fread(&z,sizeof(T),1,f)==1,"read");}
template<int B=Q> inline I mul(I x,I y) {
    I a=x>>64,c=y>>64;
    H u=H(x),v=H(y);
    I d=I((U(u)*v)>>64)+c*u+a*v;
    return a*c*(I(1)<<(128-B))+(d>>(B-64));
}
inline I mag(I x){return x<0?-x:x;}
inline double dbl(I x){return double(x)/double(one);}
struct Z{
    I r,i;
    Z operator+(const Z& w)const{return {r+w.r,i+w.i};}
    Z operator-(const Z& w)const{return {r-w.r,i-w.i};}
    Z operator*(const Z& w)const{return {mul(r,w.r)-mul(i,w.i),mul(r,w.i)+mul(i,w.r)};}
    Z operator*(I w)const{return {mul(r,w),mul(i,w)};}
    Z conj()const{return {r,-i};}
};
struct Pow{int a,b;};
struct Entry{Z w;I u;};
struct Slot{int im;Pow w[3];Z n,t,curv;Entry coef[3][3];};
static I logtwo;
static I reci(I w) {
    check(w>=one/4&&w<=one*32,"reciprocal argument");
    I a=I((1./dbl(w))*double(one));
    for(int j=0;j<2;j++)a+=mul(a,one-mul(w,a));
    check(mag(mul(a,w)-one)<=65,"reciprocal residual");
    return a;
}
static I ln(I w){
    check(w>=one/2&&w<one*16,"logarithm");
    I c=0;
    while(w*3>=one*4){w>>=1;c+=logtwo;}
    while(w*3<one*2){w*=2;c-=logtwo;}
    I a=mul(w-one,reci(w+one)),b=mul(a,a);
    I y=0;
    for(int k=55;k>=1;k-=2)y=one/k+mul(y,b);
    return c+2*mul(y,a);
}
template<int J> I expr(I x) {
    const I t=x>>J;
    check(mag(t)<=(one>>3)&&x<=2*one,"exp range");
    I a=one;
    for(int j=24;j>0;j--)a=one+mul(a,t)/j;
    for(int j=0;j<J;j++)a=mul(a,a);
    return a;
}
static Z phase(I x) {
    const I t=x>>10;
    check(mag(t)<=one>>3,"phase range");
    Z a={one,0};
    for(int j=24;j>0;j--)a={one-mul(t,a.i)/j,mul(t,a.r)/j};
    for(int j=0;j<10;j++)a=a*a;
    return a;
}
struct Positive{
    int e;
    I val,m,logv;
    void init(I v,bool islog){
        if(islog){
            check(v>=0&&v<1000*one,"log coord");
            logv=-mul(v,logtwo);
            e=int((v+one-1)>>Q);
            m=expr<4>(mul(logtwo,e*one-v));
            val=e>120?0:m>>e;
        }else{
            check(v>0&&v<=one,"coordinate");
            val=v;e=0;m=v;
            while(m<one){m*=2;e++;}
            logv=ln(m)-e*logtwo;
        }
    }
    I times(int g)const{check(e>=g,"positive factor");return e>g+120?0:(m>>(e-g));}
};
struct Factor{
    I r[25];Z z[11];
    void init(I x){
        I a=expr<8>(x/24);
        Z v=phase(x*4/25);
        r[0]=one;z[0]={one,0};
        for(int j=1;j<=18;j++)r[j]=mul(r[j-1],a);
        for(int j=1;j<=10;j++)z[j]=z[j-1]*v;
    }
    Z value(Pow w,int shift=0)const{return (w.b>=0?z[w.b]:z[-w.b].conj())*r[w.a-shift];}
};
struct Knot {
    Positive k;
    I d,ld;
    void init(I y){
        k.init(y,true);d=one+k.val;ld=ln(d);
    }
};
struct Point{
    I w[3];Factor p[3];
    void make(const Positive& s,const Knot& k,bool minus){
        int g=std::min(s.e,k.k.e);
        I a=s.times(g),b=k.k.times(g),x=s.val,y=k.k.val;
        if(!minus){
            w[0]=ln(3*one-2*x+mul(x,y));
            w[1]=ln(a+mul(b,3*one-2*x))-g*logtwo;
            w[2]=s.logv+k.ld;
        }else{
            w[0]=ln(a+mul(b,(3*one-x)/2))-g*logtwo;
            w[1]=ln((3*one-x)/2+mul(x,y));
            w[2]=ln((3*one-x)/2)+k.ld;
        }
        for(int j=0;j<3;j++)p[j].init(w[j]);
    }
};
struct Rule {
    Slot slot[M];
    I R[C][C];
    bool minus,field;
    int nr,ny,width;
    vector<int> orient;
    vector<array<Positive,C>> rad;
    vector<array<Knot,C>> ang;
    vector<I> raw;
    vector<double> table;
    Rule(FILE* f) {
        int n,k;in(f,n);in(f,k);field=k;
        check(n==C,"rule size");
        in(f,logtwo);in(f,R);
        for(auto& x:slot){
            in(f,x.im);in(f,x.w);in(f,x.n);in(f,x.t);in(f,x.curv);
            for(auto w:x.w)check(w.a<=18&&w.a>=0&&std::abs(w.b)<=10,"power");
            if(field)in(f,x.coef);
        }
        in(f,k);minus=k;in(f,nr);in(f,ny);
        check(nr>0&&nr<1024&&ny>0&&ny<1024,"tile count");
        ang.resize(ny);rad.resize(nr);orient.resize(nr);
        for(auto& a:ang)for(auto& u:a){I x;in(f,x);u.init(x);}
        for(auto& a:rad){
            int log;in(f,log);orient[&a-rad.data()]=log;
            for(auto& u:a){I x;in(f,x);u.init(x,bool(log));}
        }
        check(std::getc(f)==EOF,"unused input");
        width=field?0:N;
    }
    void scalar(I* dest,const Positive& s,const Knot& y)const{
        I x=one-s.val,k=y.k.val;
        if(x==0) {
            I val=mul(one-k+mul(k,k),reci(y.d));
            for(int j=0;j<M;j++){
                Z t=slot[j].n*val;
                dest[j]=t.r;if(slot[j].im>=0)dest[slot[j].im]=t.i;
            }
            return;
        }
        int e=0;
        while(x<one){x*=2;++e;}
        check(e<=16,"radial denominator");
        const I fac=reci(mul(x,x))*(minus?4:1);
        Point a;a.make(s,y,minus);
        for(int j=0;j<M;j++){
            const Slot& m=slot[j];
            Z A[3],B[3],D[3];
            for(int h=0;h<3;h++){
                A[h]=a.p[0].value(m.w[h]);B[h]=a.p[1].value(m.w[h]);D[h]=a.p[2].value(m.w[h]);
            }
            Z v={0,0};
            for(auto r:pick)v=v+(A[r[0]]*B[r[1]])*D[r[2]];
            Z t={y.d-v.r/6,-v.i/6};
            check(mag(t.r)<(one*128>>(2*e))&&mag(t.i)<(one*128>>(2*e)),"scalar numerator");
            t=(t*(fac)) ;
            dest[j]=t.r*(I(1)<<(2*e));
            if(m.im>=0)dest[m.im]=t.i*(I(1)<<(2*e));
        }
    }
    void matrix(I* out,const Positive& s,const Knot& y,const Positive& lo,const Knot& last,bool extra)const {
        Point a;a.make(s,y,minus);
        const int e=std::min(lo.e,last.k.e);
        I A=ln(lo.times(e)+last.k.times(e))-e*logtwo,B=lo.logv;
        // two nonzero tangent columns at the first coordinate, one each at the second and third
        I q[4]={expr<12>((A-a.w[0])*7/8),expr<12>((B-a.w[0])*7/8),
                expr<12>((A-a.w[1])*7/8),expr<12>((B-a.w[2])*7/8)};
        for(I v:q)check(v>=0&&v<=3*one,"basis ratio");
        constexpr int nr=6;
        constexpr int xx[nr]={0,0,0,1,1,2},yy[nr]={0,1,2,1,2,2};
        I m[3][nr]={{mul(q[0],q[0]),-2*mul(q[0],q[2]),0,mul(q[2],q[2]),0,0},
                    {mul(q[0],q[1]),-mul(q[1],q[2]),-mul(q[0],q[3]),0,mul(q[2],q[3]),0},
                    {mul(q[1],q[1]),0,-2*mul(q[1],q[3]),0,0,mul(q[3],q[3])}};
        I flat[3]={m[0][0]*2,m[1][0],m[2][0]*2};
        if(extra){
            I r0=expr<4>(A*7/8),r1=expr<4>(B*7/8),d=reci(y.d);
            flat[0]=2*mul(mul(r0,r0),d);flat[1]=mul(mul(r0,r1),d);flat[2]=2*mul(mul(r1,r1),d);
            if(s.val==one){
                I k=y.k.val;
                I t=6*mul(one-k+mul(k,k),mul(d,d));
                I h0=3*mul(mul(r0,k-one),d),h1=-3*mul(r1,d);
                I hh[3]={mul(h0,h0),mul(h0,h1),mul(h1,h1)};
                for(int i=0;i<3;i++)flat[i]=(mul(t,flat[i])+2*mul(hh[i],d))/(minus?4:1);
            }
        }
        const int z=minus?N+M:N;
        const int size=z+(extra?N:0);
        Z base[3];
        for(int j=0;j<M;j++) {
            const Slot& f=slot[j];
            Z L[nr]={};I U[nr]={};
            struct Pair{Z x[3];I w[3];};
            Pair b[3][3];
            for(int k=0;k<3;k++)for(int u=0;u<3;u++){
                Pow w=f.w[u];auto& t=b[k][u];
                for(int v=0;v<3;v++) {
                    t.x[v]=w.a<3*v?Z{0,0}:a.p[k].value(w,v*3);
                    if(minus)t.w[v]=w.a<3*v?0:a.p[k].r[w.a-3*v];
                }
            }
            for(auto p:pick){
                const Pair& g0=b[0][p[0]];const Pair& g1=b[1][p[1]];const Pair& g2=b[2][p[2]];
                for(int k=0;k<nr;k++){
                    const Entry& c=f.coef[p[xx[k]]][p[yy[k]]];
                    if(!(c.w.r|c.w.i))continue;
                    int h=(xx[k]==0)+(yy[k]==0),r=(xx[k]==1)+(yy[k]==1),v=2-r-h;
                    L[k]=L[k]+((g0.x[h]*g1.x[r])*g2.x[v])*c.w;
                    if(minus)U[k]+=mul(mul(mul(g0.w[h],g1.w[r]),g2.w[v]),c.u);
                }
            }
            for(int i=0;i<3;i++){
                I* dst=out+size*i;
                Z w={0,0};I u=0;
                for(int k=0;k<nr;k++)if(m[i][k]) {
                    w=w+L[k]*m[i][k];
                    if(minus)u+=mul(U[k],m[i][k]);
                }
                w={w.r/2,w.i/2};
                dst[j]=w.r;if(f.im>=0)dst[f.im]=w.i;
                if(minus)dst[N+j]=u/2;
                if(extra){
                    if(!j)base[i]=w;
                    Z dv;
                    if(s.val==one)dv=(f.curv-f.t*slot[0].curv)*flat[i];
                    else{
                        Z iz={flat[i],0};
                        dv=(w-iz)-f.t*(base[i]-iz);
                        I x=one-s.val;int t=0;
                        while(x<one){x*=2;++t;}
                        check(t<=16,"field denominator");
                        dv=dv*reci(mul(x,x));
                        check(mag(dv.r)<(128*one>>(2*t))&&mag(dv.i)<(128*one>>(2*t)),"field numerator");
                        dv={dv.r*(I(1)<<(2*t)),dv.i*(I(1)<<(2*t))};
                    }
                    dst[z+j]=dv.r;if(f.im>=0)dst[z+f.im]=dv.i;
                }
            }
        }
    }
    void transform() {
        I tmp[C][C];
        for(int a=0;a<width;a++){
            const I* q=raw.data()+a;
            for(int i=0;i<C;i++)for(int j=0;j<C;j++){
                I z=0;
                for(int l=0;l<C;l++)z+=mul<79>(R[i][l],q[(l*C+j)*width]);
                check(mag(z)<(I(128)<<96),"first transform");tmp[i][j]=z;
            }
            for(int i=0;i<C;i++)for(int j=0;j<C;j++){
                I z=0;
                for(int l=0;l<C;l++)z+=mul<79>(R[j][l],tmp[i][l]);
                check(mag(z)<(I(128)<<96),"control");
                table[(i*C+j)*width+a]=double(int64_t(z>>42))*0x1p-54;
            }
        }
    }
    void tile(FILE* f,int i,int j){
        bool first=field&&i==0&&rad[i].back().val==one;
        if(field)width=3*((minus?N+M:N)+(first?N:0));
        raw.resize(C*C*width);table.resize(C*C*width);
        for(int h=0;h<C;h++)for(int k=0;k<C;k++){
            I* dest=raw.data()+(h*C+k)*width;
            if(field)matrix(dest,rad[i][k],ang[j][h],orient[i]?rad[i].back():rad[i].front(),ang[j].back(),first);
            else scalar(dest,rad[i][k],ang[j][h]);
            for(int l=0;l<width;l++){
                check(mag(dest[l])<one*128,"node");dest[l]>>=18;
            }
        }
        transform();
        check(std::fwrite(table.data(),sizeof(double),table.size(),f)==table.size(),"write");
    }
};
int main(int argc,char**argv){
    check(argc==3,"radial INPUT OUTPUT");
    FILE* f=std::fopen(argv[1],"rb");check(f,"input");
    Rule r(f);std::fclose(f);
    f=std::strcmp(argv[2],"-")==0?stdout:std::fopen(argv[2],"wb");
    check(f,"output");
    auto tic=std::chrono::steady_clock::now();
    for(int i=0;i<r.nr;i++) {
        for(int j=0;j<r.ny;j++)r.tile(f,i,j);
        if(i%20==19||i==r.nr-1)std::fprintf(stderr,"%d tiles %.3f seconds\n",(i+1)*r.ny,
             std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count());
    }
    check(std::fclose(f)==0,"write");
}
