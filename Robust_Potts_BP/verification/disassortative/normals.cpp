// Check all static moment rows on all ordered Bernstein patches.
#include <array>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <chrono>
#include <cstdint>
#include <cstring>
using std::vector;
using std::array;
using I=int64_t;
constexpr int C=22,N=55,W=8,P=32;
void ck(bool b,const char* s){if(!b){std::fprintf(stderr,"normals: %s\n",s);std::exit(1);}}
template<class T> void get(FILE* f,T& v){ck(std::fread(&v,sizeof(T),1,f)==1,"input");}
FILE* openr(const char* p){FILE* f=std::fopen(p,"rb");ck(f,"open");return f;}
struct Work {double F[N][W],G[N][W],norm[W];};
struct Row{double v[C][W];};
using Raw=array<array<double,N>,C>;
struct Scan{
    int R,Y,J,end,offset,n,k,active[N];
    double t[32][2],margin;
    vector<Work> A;
    vector<array<double,W>> peak;
    std::uint64_t tests=0;
    Scan(FILE* settings,FILE* faces){
        get(settings,R);get(settings,Y);get(settings,J);get(settings,end);get(settings,offset);
        ck(R>J&&R<=512&&Y>0&&Y<=512&&J>=1&&J<=32,"shape");
        for(int i=0;i<J;i++)for(auto& s:t[i]){
            I z;get(settings,z);s=double(z)*0x1p-52;
            ck(0<=s&&s<=1,"mix");
        }
        ck(std::getc(settings)==EOF,"unused");
        int knots;get(faces,knots);ck(2<=knots&&knots<=400,"knots");
        for(int i=1;i<knots;i++){int tmp;get(faces,tmp);}
        get(faces,k);ck(k>0&&k<=N,"size");n=knots*2*k;
        for(int j=0;j<k;j++){get(faces,active[j]);ck(active[j]>=0&&active[j]<N,"index");}
        A.resize((n+W-1)/W);
        for(int r=0;r<n;r++) {
            auto& w=A[r/W];int i=r%W;I x[2*N];get(faces,x);
            double v=0.;
            for(int j=0;j<k;j++){
                w.F[j][i]=double(x[active[j]])*0x1p-40;
                w.G[j][i]=double(x[N+active[j]])*0x1p-40;
                v+=std::abs(w.F[j][i])+std::abs(w.G[j][i]);
            }
            ck(v>0&&v<=9001.,"norm");w.norm[i]=v;
        }
        peak.resize(A.size()*Y*C);
        margin=1.e5;
    }
    void read(FILE* f,int nrow,vector<Raw>& z)const {
        z.resize(nrow);
        ck(std::fread(z.data(),sizeof(Raw),nrow,f)==size_t(nrow),"grid data");
        for(auto& d:z)for(auto& u:d){
            for(double x:u)ck(std::abs(x)<128.,"ordinate");
            for(int i=0;i<k;i++)u[i]=u[active[i]];
        }
    }
    inline void dot(const Raw* a,int len,const double b[N][W],Row* u)const {
        for(int r=0;r<len;r+=4){
            double z[4][W]={};
            for(int j=0;j<k;j++)for(int i=0;i<4;i++)
                for(int m=0;m<W;m++)z[i][m]+=a[(r+i)/C][(r+i)%C][j]*b[j][m];
            for(int i=0;i<4;i++)std::copy_n(z[i],W,u[(r+i)/C].v[(r+i)%C]);
        }
    }
    double tri(const Row& a,const Row& b,int r,int i) {
        double x[C],y[C];
        double best=-1.e9;
        for(int j=0;j<C;j++){
            x[j]=a.v[j][i];y[j]=b.v[j][i];
            best=std::max(best,x[j]+y[j]);
        }
        for(int d=0;d<2;d++){
            const double p=t[r][d];double c[C];std::copy_n(y,C,c);
            for(int j=1;j<C;j++){
                int o=d?j:0;
                for(int s=0;s<C-j;s++)c[s]=(1.-p)*c[s]+p*c[s+1];
                for(int s=0;s<C-j;s++)best=std::max(best,c[s]+x[o+s]);
            }
        }
        tests++;
        return best;
    }
    void scan(FILE* f,FILE* g,FILE* h){
        constexpr double tol=6.e-10;
        Row a[P],b[P],u[P];
        vector<Raw> D,E,V;
        for(int r=0;r<R;r++){
            read(f,Y*C,D);
            bool has=r<J||end||r==J;
            if(r==J&&end)read(h,Y*C,V);
            if(has)read(r<J||!end?g:h,Y*C,E);
            for(int y=0;y<Y*C;y+=P) {
                int count=std::min(P,Y*C-y);
                ck(count%2==0,"even block");
                for(int l=0;l<int(A.size());l++){
                    auto& p=A[l];int z=std::min(W,n-l*W);
                    dot(D.data()+y,count*C,p.F,a);
                    if(has)dot(E.data()+y,count*C,p.G,b);
                    if(r==J&&end)dot(V.data()+y,count*C,p.G,u);
                    double bad[W];std::fill_n(bad,W,-1.e10);
                    for(int j=0;j<count;j++){
                        if(r<J) {
                            double F[W],G[W];
                            std::copy_n(a[j].v[0],W,F);std::copy_n(b[j].v[0],W,G);
                            for(int s=1;s<C;s++)for(int i=0;i<W;i++){
                                F[i]=std::max(F[i],a[j].v[s][i]);G[i]=std::max(G[i],b[j].v[s][i]);
                            }
                            for(int i=0;i<z;i++){
                                double v=F[i]+G[i];if(v>=-tol*p.norm[i])v=tri(a[j],b[j],r,i);
                                bad[i]=std::max(bad[i],v);
                            }
                        }else{
                            auto& v=peak[(y+j)*A.size()+l];
                            if(r==J){
                                auto& w=end?u[j]:b[j];
                                std::copy_n(w.v[0],W,v.begin());
                                for(int s=1;s<C;s++)for(int i=0;i<W;i++)v[i]=std::max(v[i],w.v[s][i]);
                            }
                            if(!end){
                                double fmax[W];std::copy_n(a[j].v[0],W,fmax);
                                for(int s=1;s<C;s++)for(int i=0;i<W;i++)fmax[i]=std::max(fmax[i],a[j].v[s][i]);
                                for(int i=0;i<W;i++)bad[i]=std::max(bad[i],v[i]+fmax[i]);
                            }else{
                                for(int w=0;w<C;w++){
                                    int s=r<32?C-1-w:w;
                                    for(int i=0;i<W;i++){
                                        v[i]=std::max(v[i],b[j].v[s][i]);
                                        bad[i]=std::max(bad[i],v[i]+a[j].v[s][i]);
                                    }
                                }
                            }
                        }
                    }
                    for(int i=0;i<z;i++){
                        if(!(bad[i]<-tol*p.norm[i])){
                            std::fprintf(stderr,"r %d y %d row %d bound %.12g\n",r,y,l*W+i,bad[i]/p.norm[i]);
                            ck(false,"moment inequality");
                        }
                        margin=std::min(margin,-bad[i]/p.norm[i]);
                    }
                }
            }
        }
        ck(std::getc(f)==EOF&&std::getc(g)==EOF,"grid extra");
        if(end)ck(std::getc(h)==EOF,"tail extra");
    }
};
int main(int argc,char**argv){
    ck(argc==5||argc==6,"normals SETTINGS FACES PLUS MINUS [TAIL]");
    ck(std::numeric_limits<double>::is_iec559&&std::numeric_limits<double>::digits==53,"need binary64");
    auto t=std::chrono::steady_clock::now();
    FILE* a=openr(argv[1]);FILE* b=openr(argv[2]);
    Scan s(a,b);
    std::fclose(a);std::fclose(b);
    ck((argc==6)==bool(s.end),"type");
    FILE* f=openr(argv[3]);FILE* g=openr(argv[4]);FILE* h=s.end?openr(argv[5]):nullptr;
    s.scan(f,g,h);
    std::fclose(f);std::fclose(g);if(s.end)std::fclose(h);
    std::printf("%d normals, %llu triangle checks, margin %.12g, %.3f s\n",s.n,
        (unsigned long long)s.tests,s.margin,std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count());
}
