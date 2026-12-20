// Face inequalities for a continuous tube of characteristic functions.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
using I=__int128;
using D=int64_t;
using std::vector;
using std::array;
constexpr int M=37,N=55;
constexpr int ij[N-M]={5,7,10,12,13,15,17,19,20,22,24,26,27,29,31,33,34,36};
using Plane=array<D,2*N>;
using Family=array<Plane,2*N>;
using Dist=array<D,N>;
using Values=array<D,5*N+1>;
void check(bool v,const char* msg){
    if(!v){std::fprintf(stderr,"profile error: %s\n",msg);std::exit(1);}
}
template<class T> static void input(FILE* f,T& x){
    check(std::fread(&x,sizeof(x),1,f)==1,"short read");
}
template<class T> T mag(T x){return x<0?-x:x;}
struct Info{
    vector<Family> R;
    vector<int> ms;
    Info(FILE* f){
        int n;input(f,n);check(2<=n&&n<=400,"size");
        ms.resize(n-1);R.resize(n);
        for(int &m:ms){input(f,m);check(m>0&&m<=64,"parts");}
        for(auto& A:R){
            input(f,A);
            for(auto& w:A){
                I u=0;
                for(auto v:w)u+=mag(I(v));
                check(0<u&&u<=(I(9000)<<40),"normal");
            }
        }
    }
};
struct Segment{
    Values F[13];
    Dist d[2];
    Plane err;
    Segment(FILE* f) {
        input(f,F);input(f,d);input(f,err);
        for(auto& r:F)for(auto v:r)check(mag(I(v))<(I(64)<<54),"data bound");
        for(auto& r:d)for(auto v:r)check(v>0&&v<(D(1)<<45),"width");
        for(auto v:err)check(v>=0&&v<(D(64)<<54),"error bound");
    }
    I face(int i,int j,int m,const Plane& u,const Plane& v)const{
        Plane A[2];
        I e=0;
        for(int t=0;t<2*N;t++) {
            for(int b=0;b<2;b++)A[b][t]=(m-j-b)*u[t]+(j+b)*v[t];
            e+=I(std::max(mag(A[0][t]),mag(A[1][t])))*err[t];
        }
        // E floor and nonlinear cost ceiling in 2^-50. Jacobian ceiling in 2^-45.
        const I cost=(e>>44)/m+1;
        I prev=0,best=I(1)<<119;
        const int col=i/2,sgn=i%2?1:-1;
        for(int k=0;k<=13;k++){
            I E=0,L[N]={};
            for(int p=0;p<2;p++){
                int w=p?k:13-k;if(!w)continue;
                const D* a=A[p].data();
                const D* b=a+N;
                const D* f=F[k-p].data();
                const D* gs=f+2*N;
                const D* fa=gs+N;
                const D ga=fa[N];
                I st=0,l=0;
                for(int t=0;t<2*N;t++)st+=I(a[t])*f[t];
                for(int t=0;t<N;t++)l+=I(b[t])*gs[t];
                E+=w*st;L[0]+=w*l;
                for(int t=1;t<M;t++)L[t]+=w*(I(a[t])*fa[t]+I(b[t])*ga);
                for(int t=M;t<N;t++) {
                    int r=ij[t-M];
                    L[t]+=w*(I(a[t])*fa[r]-I(a[r])*fa[t]+I(b[t])*ga);
                    L[r]+=w*I(a[t])*fa[t];
                }
            }
            L[col]-=sgn*(I(13*m)<<94);
            I V[2];
            for(int p=0;p<2;p++)V[p]=((E>>44)/(13*m)-1-cost+I(d[p][col])*16)*(I(1)<<41);
            for(int t=0;t<N;t++){
                I h=(mag(L[t])>>49)/(13*m)+1;
                for(int p=0;p<2;p++)V[p]-=h*d[p][t];
            }
            best=std::min(best,(14-k)*V[0]+k*prev);
            prev=V[1];
        }
        return std::min(best,14*prev);
    }
};
void faces(const Info& h,FILE* f){
    I best=I(1)<<119;int count=0;
    for(size_t k=0;k<h.ms.size();k++) {
        int m=h.ms[k];
        for(int j=0;j<m;j++){
            Segment X(f);
            for(int i=0;i<2*N;i++){
                I z=X.face(i,j,m,h.R[k][i],h.R[k+1][i]);
                best=std::min(best,z);count++;
                if(z<=14*(I(1)<<(91-34))) {
                    std::fprintf(stderr,"at %zu %d %d %.15g\n",k,j,i,double(z)*0x1p-91/14);
                    check(false,"face");
                }
            }
        }
    }
    check(std::getc(f)==EOF,"extra data");
    std::printf("verified %d faces, minimum %.12g\n",count,double(best)*0x1p-91/14);
}
static constexpr int STEP=320,WIDE=8;
struct Work {double coeff[2*N][WIDE],norm[WIDE];};
void hull(const Info& h,FILE* g){
    check(std::numeric_limits<double>::is_iec559&&std::numeric_limits<double>::digits==53,"need binary64");
    const int rows=int(h.R.size())*2*N;
    vector<Work> A((rows+WIDE-1)/WIDE);
    for(size_t b=0;b<A.size();b++)for(int i=0;i<WIDE;i++) {
        int r=std::min(int(b)*WIDE+i,rows-1);
        const Plane& x=h.R[r/(2*N)][r%(2*N)];
        double v=0;
        for(int j=0;j<2*N;j++){double a=double(x[j])*0x1p-40;A[b].coeff[j][i]=a;v+=std::abs(a);}
        A[b].norm[i]=v;
    }
    double best=100.;
    double V[STEP][2*N];
    constexpr int count=27*27*19*19;
    for(int a=0;a<count;a+=STEP){
        int n=std::min(STEP,count-a);
        for(int i=0;i<n;i++){
            input(g,V[i]);
            for(double y:V[i])check(std::abs(y)<8,"ordinate");
        }
        for(int i=n;i%4;i++)std::copy_n(V[n-1],2*N,V[i]);
        for(const Work& b:A) {
            double top[WIDE];
            std::fill_n(top,WIDE,-1.e8);
            for(int i=0;i<n;i+=4){
                double z[4][WIDE]={};
                for(int j=0;j<2*N;j++)
                    for(int k=0;k<4;k++)
                        for(int t=0;t<WIDE;t++)z[k][t]+=V[i+k][j]*b.coeff[j][t];
                for(int k=0;k<4;k++)
                    for(int t=0;t<WIDE;t++)top[t]=std::max(top[t],z[k][t]);
            }
            for(int t=0;t<WIDE;t++){
                best=std::min(best,-top[t]/b.norm[t]);
                check(-top[t]>1.10e-10*b.norm[t],"static inequality");
            }
        }
    }
    check(std::getc(g)==EOF,"extra grid");
    std::printf("certified %d normals on %d ordinates, minimum per unit norm %.12g\n",rows,count,best);
}

int main(int argc,char**argv){
    check((I(-3)>>1)==-2,"need arithmetic shift");
    check(argc==2||argc==3,"usage: profile INPUT [GRID]");
    auto t=std::chrono::steady_clock::now();
    FILE* f=std::fopen(argv[1],"rb");check(f,"open profile");
    Info H(f);faces(H,f);std::fclose(f);
    if(argc==3){FILE* g=argv[2][0]=='-'?stdin:std::fopen(argv[2],"rb"); check(g,"open grid");hull(H,g);std::fclose(g);}
    std::printf("%.3f s\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count());
}
