// Appendix R. A homogeneous Bernstein coefficient is indexed by its counts.
// All input matrices are fixed-point integers. Floating-point comparisons
// are padded as described in the proof. The 2-variable search is auxiliary.
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <array>
#include <algorithm>
#include <vector>
#include <map>
#include <cstring>
#include <limits>
#include <cstdlib>
using namespace std;
constexpr int D=6,L=48,F=20;
constexpr double W=1.e12;
void ensure(bool z,int i=0){if(!z){fprintf(stderr,"tilted generator check failed at %d\n",i);exit(2);}}
int64_t read0(){int64_t v;ensure(fread(&v,sizeof(v),1,stdin)==1,1);return v;}
int integral(int lo,int hi){auto v=read0();ensure(lo<=v&&v<=hi,2);return (int)v;}
double real0(double x=1.e4){double t=(double)read0()/W;ensure(abs(t)<=x,3);return t;}
using Row=array<double,D>;
using Tag=array<int,D>;
struct Matrix{
    double a[D][D];
    void add(double b,const Matrix& y){
        for(int i=0;i<D;i++)for(int j=0;j<D;j++)a[i][j]+=b*y.a[i][j];
    }
};
constexpr int nmax=(D-1)*D/2;
struct Tangent{
    double a[nmax];
    void set(const Matrix &X,int q,double d=1.){
        int h=0;
        for(int i=0;i<q-1;i++)for(int j=i;j<q-1;j++){
            a[h++]=((X.a[i][j]-X.a[i][q-1])+(X.a[q-1][q-1]-X.a[q-1][j]))*d;
        }
        for(;h<nmax;h++)a[h]=0.;
    }
    void diag(const Row &v,int q){
        int h=0;
        for(int i=0;i<q-1;i++)for(int j=i;j<q-1;j++)a[h++]=v[q-1]+(i==j?v[i]:0.);
        for(;h<nmax;h++)a[h]=0.;
    }
    void add(double b,const Tangent &y){
        for(int k=0;k<nmax;k++)a[k]+=b*y.a[k];
    }
};
struct Item{
    int a,h;
    Tag perm;
};
struct Step{
    Item e[D];int len=0;
};
using Data=vector<Matrix>;
struct Level{
    int t,n,q;
    vector<Tag> keys;
    map<Tag,int> rank;
    vector<Step> rule;
    void list(int low,int d,int bound,Tag &z){
        if(d==0){rank[z]=(int)keys.size();keys.push_back(z);return;}
        if(low==q)return;
        for(int h=min(bound,d);h>0;h--){z[low]=h;list(low+1,d-h,h,z);}
        z[low]=0;
    }
    void init(int symbols,int degree,bool short0,Level *prev){
        q=symbols;t=short0;n=degree;
        Tag z{};list(t,n,n,z);
        if(n==0)return;
        rule.resize(keys.size());
        for(int j=0;j<int(keys.size());j++){
            Step &p=rule[j];
            for(int i=t;i<q;i++)if(keys[j][i]){
                Item &g=p.e[p.len++];
                Tag b=keys[j];
                g.h=b[i]--;
                for(int u=0;u<D;u++)g.perm[u]=u;
                int h=i;
                while(h+1<q&&b[h]<b[h+1]){
                    swap(b[h],b[h+1]);g.perm[h+1]=h;h++;
                }
                g.perm[i]=h;
                g.a=prev->rank.at(b);
            }
        }
    }
    void lift(const Data &A,Data &B)const{
        B.resize(keys.size());
        for(int j=0;j<int(keys.size());j++){
            Matrix Y{};
            auto &r=rule[j];
            for(int l=0;l<r.len;l++){
                auto &g=r.e[l];
                for(int i=0;i<q;i++)for(int k=0;k<q;k++)
                    Y.a[i][k]+=g.h*A[g.a].a[g.perm[i]][g.perm[k]];
            }
            for(int i=0;i<q;i++)for(int k=0;k<q;k++)Y.a[i][k]/=n;
            B[j]=Y;
        }
    }
};
struct Coeff{
    vector<double> w,err;
    double di;
};
struct Record{
    vector<Tangent> full,corr;
    Data init;
    double maxentry=0.;
};
struct Setup{
    int q,m,n,nt,ne;
    double s,err,guard;
    vector<Level> whole,rest;
    vector<Step> core;
    vector<Tangent> rhs;
    vector<Coeff> end;
    vector<vector<double>>V;
    vector<vector<pair<int,Tag>>> in;
    vector<Row> weight;
    vector<double>denom;
    void start(){
        q=integral(5,6);m=integral(4,F);n=integral(m,L);nt=integral(1,40);
        ne=integral(1,400);s=real0(1.);err=real0(.05);guard=real0(.06);
        ensure(.023<=s&&s<=.94&&err>=0.&&guard>=.00001,6);
        whole.resize(n+1);rest.resize(n+1);
        V.resize(n+1);denom.resize(n+1);
        for(int j=0;j<=n;j++){
            whole[j].init(q,j,false,j?&whole[j-1]:nullptr);
            rest[j].init(q,j,true,j?&rest[j-1]:nullptr);
            V[j].resize(m+1);double g=0.;
            for(int i=0;i<=m;i++){
                V[j][i]=real0(30.);
                if(j+m-i>n)ensure(V[j][i]==0.,7);
                g+=abs(V[j][i]);
            }
            ensure(g<=30.,8);
            denom[j]=(n+1.)/((n+1.)-s*j);
        }
        auto &K=whole[n].keys;
        core.resize(K.size());rhs.resize(K.size());
        // Put each coordinate in turn in the distinguished position.
        for(int j=0;j<int(K.size());j++){
            Row d{};
            for(int i=0;i<q;i++){
                Item &g=core[j].e[i];
                int k=K[j][i];d[i]=denom[k];g.h=k;
                Tag z{};
                for(int h=0;h<q;h++){
                    g.perm[h]=h<i?h+1:(h==i?0:h);
                    if(h!=i)z[g.perm[h]]=K[j][h];
                }
                g.a=rest[n-k].rank.at(z);
            }
            rhs[j].diag(d,q);
        }
        in.resize(m+1);
        for(int h=0;h<=m;h++){
            for(auto z:rest[m-h].keys){
                z[0]=h;
                Tag p{};for(int j=0;j<D;j++)p[j]=j;
                int i=0;
                while(i+1<q&&z[i]<z[i+1]){swap(z[i],z[i+1]);p[i+1]=i;i++;}
                p[0]=i;
                in[h].push_back({whole[m].rank.at(z),p});
            }
        }
        end.resize(ne);
        for(auto &v:end){
            v.w.resize(n+1);v.err.resize(m+1);
            v.di=0.;double a=0.,b=0.;
            for(int i=0;i<=n;i++){
                double h=real0(1.);
                v.w[i]=h;a+=h;v.di+=h*denom[i];
                ensure(h>=0.,10);
            }
            ensure(abs(a-1.)<.00001,11);
            for(auto &h:v.err){h=real0(40.);b+=abs(h);}
            ensure(b<48.,12);
        }
    }
    void prepare(Record &R){
        // The input is the homogeneous polynomial K, already centered.
        Data H(whole[m].keys.size());
        double high=0.;
        for(auto &A:H){
            for(int i=0;i<q;i++)for(int j=0;j<q;j++){
                A.a[i][j]=real0(1000.);
                high=max(high,abs(A.a[i][j]));
                if(i>j)ensure(A.a[i][j]==A.a[j][i],13);
            }
        }
        R.maxentry=high;R.init=H;
        vector<Data> cur(m+1),E(n+1);Data temp;
        vector<vector<Tangent>> C(m+1);
        const int width=(int)rest[m].keys.size();
        for(int k=0;k<=n;k++){
            // k draws among the undistinguished coordinates
            if(k<=m){
                int h=m-k;
                auto &U=cur[h];U.resize(in[h].size());
                for(int a=0;a<int(U.size());a++){
                    auto &u=in[h][a];
                    const Matrix &A=H[u.first];
                    for(int i=0;i<q;i++)for(int j=0;j<q;j++)
                        U[a].a[i][j]=A.a[u.second[i]][u.second[j]]*(i==0?1.-s:1.)*(j==0?1.-s:1.);
                }
            }
            int j=n-k;
            E[j].resize(rest[k].keys.size());
            for(int h=max(0,m-k);h<=m;h++){
                if(k>m-h){rest[k].lift(cur[h],temp);cur[h].swap(temp);}
                for(int a=0;a<int(cur[h].size());a++)E[j][a].add(V[j][h],cur[h][a]);
                if(k==m){
                    C[h].resize(width);
                    for(int a=0;a<width;a++)C[h][a].set(cur[h][a],q,1./(s*s));
                }
            }
        }
        for(int k=m+1;k<=n;k++){whole[k].lift(H,temp);H.swap(temp);}
        R.full.resize(H.size());
        for(int a=0;a<int(H.size());a++){
            Matrix X{};X.add(s-q,H[a]);
            for(int i=0;i<q;i++){
                auto &g=core[a].e[i];auto &A=E[g.h][g.a];
                for(int l=0;l<q;l++)for(int k=0;k<q;k++)
                    X.a[l][k]+=A.a[g.perm[l]][g.perm[k]];
            }
            R.full[a].set(X,q,1./(s*s));
        }
        R.corr.resize(ne*width);
        for(int j=0;j<ne;j++)for(int a=0;a<width;a++){
            Tangent t{};
            for(int h=0;h<=m;h++)t.add(end[j].err[h],C[h][a]);
            R.corr[j*width+a]=t;
        }
    }
};
static bool ok(const Tangent &X,const Tangent &D0,int k,double s){
    double B[D-1][D-1];
    int t=0;
    for(int i=0;i<k;i++)for(int j=i;j<k;j++){
        B[i][j]=D0.a[t]*s-X.a[t];
        if(i==j)B[i][j]-=1.e-6;
        if(!(abs(B[i][j])<=1.e6))return false;
        t++;
    }
    for(int i=0;i<k;i++){
        if(!(B[i][i]>1.e-12))return false;
        for(int j=i+1;j<k;j++){
            double p=B[i][j]/B[i][i];
            for(int l=j;l<k;l++){
                B[j][l]-=p*B[i][l];
                if(!(abs(B[j][l])<=1.e6))return false;
            }
        }
    }
    return true;
}
struct Test:Setup{
    bool accept0(double s0,const Tangent &X,const Tangent &D0)const{return ok(X,D0,q-1,s0);}
    // For the product B(y)D(y), each Bernstein control averages
    // controls i,j with i+j fixed, with hypergeometric weights.
    struct Mix{
        int len=0;
        const Record *v[40];
        double w[40];
        void add(Tangent& X,int k,bool outer)const{
            for(int j=0;j<len;j++)X.add(w[j],outer?v[j]->corr[k]:v[j]->full[k]);
        }
        double init(int k,int i,int j)const{
            double ans=0.;
            for(int l=0;l<len;l++)ans+=w[l]*v[l]->init[k].a[i][j];
            return ans;
        }
    };
    int steps=0;
    double upper(const Tangent &X,const Tangent &D0,double start){
        if(accept0(start,X,D0))return start;
        double a=start,b=a+.01;
        for(;;){
            ensure(b<1000.,15);
            if(accept0(b,X,D0))break;
            b=a+2.*(b-a);
        }
        while(b-a>.001){
            double m0=.5*(a+b);
            if(accept0(m0,X,D0))b=m0;else a=m0;
        }
        return b;
    }
    double run(const Record&A,const Record &R,const Mix &mix,double h,double *detail=nullptr){
        // core upper by first (largest) count
        double vals[L+1]={};double best=0.;
        for(int k=n/2+1;k<=n;k++)vals[k]=-200.;
        for(int i=0;i<int(A.full.size());i++){
            int k=whole[n].keys[i][0];
            Tangent X=A.full[i];X.add(-h,R.full[i]);mix.add(X,i,false);
            if(vals[k]==-200.){
                double u=0.;
                if(accept0(0.,X,rhs[i])){
                    double l=-.25;
                    while(l>-100.&&accept0(l,X,rhs[i])){u=l;l*=2.;}
                    for(int b0=0;b0<12;b0++){
                        double w=.5*(l+u);
                        if(accept0(w,X,rhs[i]))u=w;else l=w;
                    }
                }
                vals[k]=u;
            }
            vals[k]=upper(X,rhs[i],vals[k]);
            best=max(best,vals[k]);
        }
        for(int k=0;k<=n/2;k++)vals[k]=best;
        if(detail)detail[0]=best;
        const int width=(int)rest[m].keys.size();
        for(int j=0;j<ne;j++){
            Tangent M{},N{};
            double a=0.,c=0.;
            for(int k=0;k<=n;k++){double z=end[j].w[k]*vals[k];a+=z;c+=z*denom[k];}
            Row d{},e{};
            for(int i=0;i<q;i++){d[i]=(i==0?c:a);e[i]=i==0?end[j].di:1.;}
            M.diag(d,q);N.diag(e,q);
            for(int l=j*width;l<(j+1)*width;l++){
                Tangent X=M;
                X.add(1.,A.corr[l]);X.add(-h,R.corr[l]);mix.add(X,l,true);
                best=upper(X,N,best);
            }
        }
        if(detail)detail[1]=best;
        double scale=0.;
        for(int k=0;k<int(A.init.size());k++)for(int i=0;i<q;i++)for(int j=0;j<q;j++){
            scale=max(scale,abs(A.init[k].a[i][j]-h*R.init[k].a[i][j]+mix.init(k,i,j)));
        }
        // The input records need not be small separately.
        double error=q*q*err*scale/(s*s);
        if(detail)detail[2]=error;
        steps++;
        return best+error+guard;
    }
};
double choose0(int n,int k){
    double x=1.;
    for(int i=1;i<=k;i++)x=x*(n-i+1)/i;
    return x;
}
int main(){
    ensure(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    for(;;){
        int64_t f;auto end=fread(&f,8,1,stdin);
        if(!end)return 0;
        ensure(f==2117);
        Test g;g.start();
        int num=integral(1,1000);
        Record R;g.prepare(R);
        vector<Record> T(g.nt);
        for(auto &Z:T)g.prepare(Z);
        for(int k=0;k<num;k++){
            Record A;g.prepare(A);
            ensure(g.nt<=20,45);
            int d=g.nt-1;
            double h[20],b[20];
            for(int j=0;j<=d;j++){
                b[j]=real0(1.);h[j]=real0(1.);
                ensure(b[j]>=0.&&h[j]>=0.,46);
            }
            for(int l=0;l<=2*d;l++){
                Test::Mix mix;
                double hh=0.,total=0.;
                for(int j=max(0,l-d);j<=min(l,d);j++){
                    int i=l-j;
                    double w=choose0(d,i)*choose0(d,j)/choose0(2*d,l);
                    hh+=h[i]*w;total+=w;
                    if(b[i]>0.){
                        mix.w[mix.len]=w*b[i];
                        mix.v[mix.len++]=&T[j];
                    }
                }
                ensure(abs(total-1.)<1.e-12,47);
                double z[3];
                double c=g.run(A,R,mix,hh,z);
                long long r=(long long)ceil(c*1.e6)+2;
                printf("%lld %.7g %.7g %.7g\n",r,z[0],z[1],z[2]);
            }
        }
        fflush(stdout);
    }
}
