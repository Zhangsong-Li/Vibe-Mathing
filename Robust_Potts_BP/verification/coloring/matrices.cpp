// Check symmetric 2 by 2 matrices with weights supplied in units 2^-48.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <limits>
#include <algorithm>
#include <cstdint>
#include <chrono>
using std::array;using std::vector;
constexpr int K=147,S=8,L=361,T=6400;
void check(bool ok,const char* msg){
    if(!ok){std::fprintf(stderr,"matrix error: %s\n",msg);std::exit(1);}
}
template<class F>void input(FILE* f,F& a){
    check(std::fread(&a,sizeof(F),1,f)==1,"short input");
}
struct Work{
    double v[K][S];
    double norm[S];
};
struct Result {
    double a[3][S];
};
int main(int argc,char**argv){
    check(argc==3,"matrices WEIGHTS GRID");
    check(std::numeric_limits<double>::is_iec559&&std::numeric_limits<double>::digits==53,"need binary64");
    auto tic=std::chrono::steady_clock::now();
    FILE* f=std::fopen(argv[1],"rb");
    check(f,"open weights");
    int n;input(f,n);check(n>0&&n<=600,"n");
    vector<Work> a((n+S-1)/S);
    for(int i=0;i<n;i++){
        int64_t b[K];input(f,b);
        double sum=0.;
        for(int j=0;j<K;j++){
            double z=double(b[j])*0x1p-48;
            a[i/S].v[j][i%S]=z;sum+=std::abs(z);
        }
        a[i/S].norm[i%S]=sum;
        check(sum<=129,"weight norm");
    }
    check(std::getc(f)==EOF,"weight count");
    std::fclose(f);
    FILE* g=argv[2][0]=='-'?stdin:std::fopen(argv[2],"rb");check(g,"open grid");
    double mat[L][3][K];double radial[L][3][55];

    for(int tile=0;tile<T;tile++) {
        if(tile==0){
            for(int j=0;j<L;j++) {
                input(g,mat[j]);input(g,radial[j]);
                for(auto& r:radial[j])for(double w:r)check(std::abs(w)<=60,"radial magnitude");
            }
        }else input(g,mat);
        for(auto& r:mat)for(auto& e:r)for(double w:e)check(std::abs(w)<=60,"magnitude");
        for(int i=0;i<n;i+=S) {
            const Work& w=a[i/S];
            for(int pt=0;pt<L;pt++){
                Result out={};
                for(int j=0;j<K;j++)
                    for(int e=0;e<3;e++)
                        for(int l=0;l<S;l++)out.a[e][l]+=w.v[j][l]*mat[pt][e][j];
                if(tile==0&&i==0){
                    for(int e=0;e<3;e++){
                        double t=0.;
                        for(int j=0;j<55;j++)t+=w.v[j][0]*radial[pt][e][j];
                        out.a[e][1]=t;
                    }
                }
                for(int l=0;l<S&&i+l<n;l++){
                    double x=out.a[0][l],y=out.a[1][l],z=out.a[2][l];
                    double norm=w.norm[(tile==0&&i+l==1)?0:l];
                    double r=norm*3.e-7+1.e-8;
                    bool ok=x>r&&z>r&&(x-r)*(z-r)>1.000000001*(std::abs(y)+r)*(std::abs(y)+r);
                    if(!ok) {
                            std::fprintf(stderr,"row %d, point %d: %.9g %.9g %.9g r %.9g\n",i+l,tile*L+pt,x,y,z,r);
                            check(false,"positive definiteness");
                    }
                }
            }
        }
    }
    check(std::getc(g)==EOF,"extra input");
    std::fclose(g);
    std::printf("%d inequalities at %d ordinates in %.3f s\n",n,T*L,
        std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count());
    return 0;
}
