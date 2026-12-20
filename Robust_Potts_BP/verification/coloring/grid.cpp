// Bernstein tables for the characteristic functions and the Hessians.
#include <array>
#include <cstring>
#include <limits>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <chrono>
using std::vector;
using I=__int128;
using U=unsigned __int128;
using H=std::uint64_t;
static constexpr int scale=102;
static constexpr I one=I(1)<<scale;
static constexpr int NX=22;
static constexpr int n18[]={0,1,4,9,15,23,32,42,53,64,75,86,96,105,113,119,124,127,128};
static constexpr int pick[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
static void check(bool cond,const char* t){
    if(!cond){std::fprintf(stderr,"grid error: %s\n",t);std::exit(1);}
}
template<class T> static void input(FILE* f,T& x){check(std::fread(&x,sizeof(x),1,f)==1,"short read");}
template<int B=scale> static inline I prod(I x,I y){
    // floor(x*y/2^B), splitting into 64-bit limbs.
    constexpr I b=I(1)<<(128-B);
    I a=x>>64,c=y>>64;
    H u=static_cast<H>(x),v=static_cast<H>(y);
    I d=I((U(u)*v)>>64)+c*u+a*v;
    return (a*c)*b+(d>>(B-64));
}
struct C{
    I x,y;
    C operator+(const C& z)const{return {x+z.x,y+z.y};}
    C operator-(const C& z)const{return {x-z.x,y-z.y};}
    C operator*(const C& z)const{return {prod(x,z.x)-prod(y,z.y),prod(x,z.y)+prod(y,z.x)};}
    C operator*(I w)const{return {prod(x,w),prod(y,w)};}
    C star()const{return {x,-y};}
};
struct Exp {int r,t;};
struct Slot {
    int im;
    Exp a[3];
    C constant;
};
struct Seed {
    I a[49],b[25],g[49];
    C c[15],d[15];
    void init(FILE* f) {
        I ax,bx,gx;
        input(f,ax);input(f,c[1]);input(f,bx);input(f,d[1]);input(f,gx);
        a[0]=b[0]=g[0]=one;
        for(int j=1;j<=24;j++){
            a[j]=prod(a[j-1],ax);b[j]=prod(b[j-1],bx);
        }
        for(int j=25;j<=48;j++)a[j]=prod(a[j-1],ax);
        for(int j=1;j<=48;j++)g[j]=prod(g[j-1],gx);
        c[0]=d[0]={one,0};
        for(int j=2;j<=14;j++){c[j]=c[j-1]*c[1];d[j]=d[j-1]*d[1];}
    }
    C ex(Exp z)const{return (z.t<0?c[-z.t].star():c[z.t])*a[z.r];}
    C pow(Exp z)const{return (z.t<0?d[-z.t].star():d[z.t])*(z.r<0?g[-z.r]:b[z.r]);}
};
struct Rule {
    int n,b,p,m,d,k,field,K;
    I tr[NX][NX];
    vector<Seed> s;
    vector<Slot> a;
    vector<I> raw;
    vector<double> tbl;
    Rule(FILE* f){
        input(f,n);input(f,b);input(f,p);input(f,m);input(f,d);input(f,k);input(f,field);
        check(n>=2 && n<NX && p>0 && p<=250000 && 0<m && m<=d && d<=160 && k<=7,"range");
        for(int i=0;i<=n;i++)for(int j=0;j<=n;j++)input(f,tr[i][j]);
        a.resize(m);
        for(auto& A:a){
            input(f,A.im);input(f,A.a);input(f,A.constant);
            check(A.im==-1||(m<=A.im&&A.im<d),"index");
            for(auto e:A.a)check(e.r>=0&&e.r<=24&&abs(e.t)<=14,"powers");
        }
        s.resize(p);for(auto& S:s) S.init(f);
        K=field?0:2*d;
        raw.resize(K*(n+1)*(n+1));tbl.resize(raw.size());
    }
    void basis(const Seed& X,const Seed& Y,const Seed& Z,I* r,bool radial,int is,int it) const{
        I D=one+X.a[24]+Z.a[24];
        for(int j=0;j<m;j++){
            const Slot& J=a[j];
            C F,G;
            if(radial && !is) {
                int x=n18[it],h=16384-128*x+x*x;
                F=G={J.constant.x*h/16384,J.constant.y*h/16384};
            }else{
                C u[3],v[3],w[3],aa[3],bb[3];
                for(int q=0;q<3;q++){
                    auto z=J.a[q];
                    u[q]=X.ex({24-z.r,-z.t});
                    v[q]=Y.ex(z);
                    aa[q]=X.ex(z)*Y.pow(z);
                    bb[q]=Z.pow(z);
                    w[q]=X.pow(z);
                }
                C f={0,0},g=f;
                for(auto h:pick){
                    f=f+u[h[0]]*v[h[2]];
                    g=g+(aa[h[0]]*bb[h[1]])*w[h[2]];
                }
                F={D-f.x/2,-f.y/2};
                G={4*D-g.x,-g.y};
                if(radial){
                    I v0=n18[is]*n18[is];
                    F={F.x*16384/v0,F.y*16384/v0};G={G.x*16384/v0,G.y*16384/v0};
                }
            }
            r[j]=F.x;r[j+d]=G.x;
            if(J.im>=0){r[J.im]=F.y;r[J.im+d]=G.y;}
        }
    }
    void xform() {
        I t[NX][NX];
        for(int a=0;a<K;a++){
            const I* f=raw.data()+a;
            for(int i=0;i<=n;i++){
                for(int j=0;j<=n;j++){
                    I z=0;
                    for(int l=0;l<=n;l++)z+=prod<81>(tr[i][l],f[(l*(n+1)+j)*K]);
                    check(-one*60<z&&z<one*60,"intermediate ordinate");
                    t[i][j]=z;
                }
            }
            for(int i=0;i<=n;i++){
                for(int j=0;j<=n;j++){
                    I z=0;
                    for(int l=0;l<=n;l++)z+=prod<81>(tr[j][l],t[i][l]);
                    check(-one*60<z&&z<one*60,"bivariate coefficient");
                    tbl[(i*(n+1)+j)*K+a]=static_cast<double>(static_cast<int64_t>(z>>(scale-55)))*0x1p-55;
                }
            }
        }
    }
    void tile(FILE* f, FILE* out) {
        int radial;
        input(f,radial);
        check(radial==0||n==18,"radial");
        for(int i=0;i<=n;i++)for(int j=0;j<=n;j++) {
            int h[3];input(f,h);
            for(int l:h)check(0<=l&&l<p,"point");
            I* r=raw.data()+(i*(n+1)+j)*K;
            basis(s[h[0]],s[h[1]],s[h[2]],r,radial,i,j);
            for(int a=0;a<K;a++)check(-one*60<r[a]&&r[a]<one*60,"pointwise bound");
        }
        xform();
        check(std::fwrite(tbl.data(),sizeof(double),tbl.size(),out)==tbl.size(),"write");
    }
};
struct Element{C a;I u;};
struct Field:Rule{
    Element coeff[37][3][3];
    I rad[NX][NX];
    static constexpr int M=37,N=55,P=2*N+M,K0=P*3;
    Field(FILE* f):Rule(f){
        check(n==18&&m==M&&d==N&&field,"field parameters");
        for(int i=0;i<=n;i++)for(int j=0;j<=n;j++)input(f,rad[i][j]);
        for(auto &A:coeff)for(auto& row:A)for(auto& E:row){input(f,E.a);input(f,E.u);}
    }
    // Rows in the two chart coordinates: (0,1), (0,2), (1,1), (2,2).
    void matrix(const Seed& X,const Seed& Y,const Seed& Z,I* row,int is,bool radial)const{
        I BF[2][4][4],AF[4][4];
        constexpr int ix[4]={0,0,1,2},col[4]={0,1,0,1};
        I inv[4]={Y.g[24],Y.g[24],Z.g[24],X.g[24]};
        for(int i=0;i<4;i++)for(int j=i;j<4;j++) {
            I sig=((i<2)==(j<2)?1:-1)*((col[i]==col[j]&&i!=j)?2:1);
            int h0=(ix[i]==0)+(ix[j]==0),h2=(i==3)+(j==3);
            int v=21*((i==1)+(j==1));
            BF[0][i][j]=sig*prod(X.a[h0*24],Y.a[v]);
            BF[1][i][j]=sig*prod(X.a[h0*24],Y.a[6-3*h2+v]);
            AF[i][j]=sig*prod(prod(inv[i],inv[j]),Y.a[21*(col[i]+col[j])]);
        }
        for(int l=0;l<M;l++) {
            const Slot& V=a[l];
            C b[3]={},h[3]={};I u[3]={};
            C xx[3],yy[3],aa[3],bb[3],cc[3];
            I abs1[3],abs2[3],abs3[3];
            for(int j=0;j<3;j++){
                const auto z=V.a[j];
                xx[j]=X.ex({18-z.r,-z.t});
                yy[j]=Y.ex({z.r?z.r-6:0,z.t});
                const int t=z.r?z.r-6:42;
                aa[j]=X.ex({t,z.t})*Y.pow(z);
                bb[j]=Z.pow(z);cc[j]=X.pow(z);
                abs1[j]=prod(X.a[t],Y.b[z.r]);abs2[j]=Z.b[z.r];abs3[j]=X.b[z.r];
            }
            for(auto p:pick) {
                const bool zero=!V.a[p[0]].r;
                const int flag=V.a[p[2]].r>0;
                const C B=xx[p[0]]*yy[p[2]],A=aa[p[0]]*bb[p[1]]*cc[p[2]];
                const I norm=prod(prod(abs1[p[0]],abs2[p[1]]),abs3[p[2]]);
                for(int i=0;i<4;i++)for(int j=i;j<4;j++) {
                    int d1=ix[i],d2=ix[j],entry=col[i]+col[j];
                    auto w=coeff[l][p[d1]][p[d2]];
                    if(!w.u)continue;
                    b[entry]=b[entry]+(B*w.a)*BF[flag][i][j];
                    I c=AF[i][j];
                    if(!zero)c=prod(c,X.a[24*((d1>0)+(d2>0))]);
                    h[entry]=h[entry]+(A*w.a)*c;
                    u[entry]+=prod(prod(norm,w.u),c);
                }
            }
            for(int e=0;e<3;e++) {
                I* r=row+P*e;
                r[l]=b[e].x/2;r[N+l]=h[e].x;r[2*N+l]=u[e];
                if(V.im>=0){r[V.im]=b[e].y/2;r[N+V.im]=h[e].y;}
                if(radial) {
                    int z=is?2*n18[is]:1;
                    I* t=row+K0+N*e;
                    I g=r[0]-r[N];
                    t[l]=(r[l]-r[N+l]-prod(V.constant.x,g))*262144/(z*z);
                    if(V.im>=0)t[V.im]=(r[V.im]-r[N+V.im]-prod(V.constant.y,g))*262144/(z*z);
                }
            }
        }
    }
    void tile(FILE* f,FILE* out){
        int use;input(f,use);check(use==0||use==1,"radial field");
        K=K0+use*3*N;
        raw.resize(K*(n+1)*(n+1));tbl.resize(raw.size());
        for(int i=0;i<=n;i++)for(int j=0;j<=n;j++) {
            int h[3];input(f,h);
            for(int l:h)check(0<=l&&l<p,"field point");
            I* r=raw.data()+(i*(n+1)+j)*K;
            matrix(s[h[0]],s[h[1]],s[h[2]],r,i,use);
            for(int a=0;a<K;a++)check(-one*60<r[a]&&r[a]<one*60,"field bound");
        }
        if(use)std::swap(tr,rad);
        xform();
        if(use)std::swap(tr,rad);
        check(std::fwrite(tbl.data(),sizeof(double),tbl.size(),out)==tbl.size(),"write field");
    }
};
template<class X> int run(FILE* f,FILE* output){
    auto start=std::chrono::steady_clock::now();
    X R(f);
    for(int i=0;i<R.b;i++){
        R.tile(f,output);
        if(R.field&&(i==0||i%400==399))std::fprintf(stderr,"tile %d %.3f s\n",i+1,
           std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    }
    check(std::getc(f)==EOF,"unused input");
    check(std::fclose(output)==0,"output flush");
    std::fclose(f);
    std::fprintf(stderr,"%d tiles, %d columns. %.3f s\n",R.b,R.K,
        std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    return 0;
}
int main(int argc,char**argv){
    check((I(-3)>>1)==-2,"need arithmetic shift");
    check(argc==3||argc==4,"usage: grid INPUT OUTPUT [field]");
    FILE* f=std::fopen(argv[1],"rb");
    check(f,"input");
    check(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits==53,"binary64");
    FILE* output=std::strcmp(argv[2],"-")==0?stdout:std::fopen(argv[2],"wb");
    check(output,"output");
    return argc==3?run<Rule>(f,output):run<Field>(f,output);
}
