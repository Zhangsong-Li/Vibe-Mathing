// Majority-coordinate substitution. A homogeneous Bernstein coefficient is indexed by its counts.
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
constexpr int D=6,L=72,F=20;
constexpr double W=1.e12;
void ensure(bool z,int i=0){if(!z){fprintf(stderr,"majority generator check failed at %d\n",i);exit(2);}}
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

struct Record{vector<Tangent>full;};
struct Setup{
    int q,m,n,nt,ne,h,w;
    double s,guard,penalty;
    vector<Level> whole,rest;
    vector<Step> core;
    vector<Tangent> rhs;
    vector<vector<double>>V,U;
    vector<vector<pair<int,Tag>>> in;
    vector<vector<int>> hi;
    vector<int> lo;
    vector<double>denom;
    vector<int> selected;
    // Low rows and high rows are normalized separately.
    vector<vector<double>> read(int r,int d){
        vector<vector<double>> A(r,vector<double>(d));
        for(auto& row:A){
            double sum=0.;
            for(auto &x:row){x=real0(65.);ensure(x>=0.,11);sum+=x;}
            ensure(sum<65.,12);
        }
        return A;
    }
    void start(){
        q=integral(5,6);m=integral(4,F);n=integral(2*m+1,L);nt=integral(1,40);
        ne=integral(1,150);s=real0(1.);guard=real0(.06);penalty=real0(.02);
        ensure(.023<=s&&s<=.98&&guard>=.00001&&penalty==0.,6);
        h=n/2;w=n-h-1;
        V=read(h+1,m+1);U=read(ne,n-h+m+1);
        whole.resize(n+1);rest.resize(n+1);denom.resize(n+1);
        for(int j=0;j<=n;j++){
            whole[j].init(q,j,false,j?&whole[j-1]:nullptr);
            rest[j].init(q,j,true,j?&rest[j-1]:nullptr);
            if(j<=h)for(double x:V[j])denom[j]+=x;
            denom[j]+=penalty*(n+1.)*(n+2.)/q/((j+1.)*(j+2.));
        }
        auto &K=whole[n].keys;
        core.resize(K.size());hi.resize(w+1);
        Data Y(K.size());
        for(int j=0;j<int(K.size());j++){
            auto &r=K[j];
            if(r[0]<=h)lo.push_back(j);
            else{
                Tag l=r;l[0]=0;
                int k=n-r[0];
                hi[k].resize(rest[k].keys.size());
                hi[k][rest[k].rank.at(l)]=j;
            }
            for(int i=0;i<q;i++){
                Y[j].a[i][i]=denom[r[i]];
                if(r[i]>h)continue;
                Item &g=core[j].e[core[j].len++];
                int k=r[i];g.h=k;
                Tag z{};
                for(int f=0;f<q;f++){
                    g.perm[f]=f<i?f+1:(f==i?0:f);
                    if(f!=i)z[g.perm[f]]=K[j][f];
                }
                g.a=rest[n-k].rank.at(z);
            }
        }
        merge(Y,{},rhs,true);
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

    }
    void merge(const Data& A,const vector<Data>&E,vector<Tangent>&out,bool field=false)const{
        vector<Data> Y;
        for(int j=h+1;j<=n;j++){
            int k=n-j;
            Data R(hi[k].size()),temp;
            for(int a=0;a<int(R.size());a++)R[a]=A[hi[k][a]];
            for(int i=k+1;i<=w;i++){rest[i].lift(R,temp);R.swap(temp);}
            Y.push_back(std::move(R));
        }
        int ix=0;
        double f=field?1.:1./(s*s);
        out.resize(lo.size()+ne*rest[w].keys.size());
        for(int i:lo)out[ix++].set(A[i],q,f);
        for(auto &z:U) for(int i=0;i<int(rest[w].keys.size());i++){
            Matrix X{};
            for(int j=0;j<=w;j++)if(z[j])X.add(z[j],Y[j][i]);
            for(int j=0;j<=m;j++){
                double a=z[w+1+j];
                if(field)X.a[0][0]+=a;
                else if(a)X.add(a,E[j][i]);
            }
            out[ix++].set(X,q,f);
        }
        ensure(ix==int(out.size()),13);
    }
    void prepare(Record &R){
        Data H(whole[m].keys.size());
        for(auto &A:H)for(int i=0;i<q;i++)for(int j=0;j<q;j++){
            A.a[i][j]=real0(1000.);
            if(i>j)ensure(A.a[i][j]==A.a[j][i],14);
        }
        vector<Data> cur(m+1),E(h+1);Data temp;
        vector<Data> C(m+1);
        for(int k=0;k<=n;k++){
            if(k<=m){
                int j=m-k;
                auto &U0=cur[j];U0.resize(in[j].size());
                for(int a=0;a<int(U0.size());a++){
                    auto &u=in[j][a];
                    const Matrix &A=H[u.first];
                    for(int i=0;i<q;i++)for(int l=0;l<q;l++)
                        U0[a].a[i][l]=A.a[u.second[i]][u.second[l]]*(i==0?1.-s:1.)*(l==0?1.-s:1.);
                }
            }
            int j=n-k;
            if(j<=h)E[j].resize(rest[k].keys.size());
            for(int i=max(0,m-k);i<=m;i++){
                if(k>m-i){rest[k].lift(cur[i],temp);cur[i].swap(temp);}
                if(j<=h&&V[j][i])for(int a=0;a<int(cur[i].size());a++)E[j][a].add(V[j][i],cur[i][a]);
                if(k==w)C[i]=cur[i];
            }
        }
        for(int k=m+1;k<=n;k++){whole[k].lift(H,temp);H.swap(temp);}
        for(int a=0;a<int(H.size());a++){
            Matrix X{};X.add(s-q,H[a]);
            for(int i=0;i<core[a].len;i++){
                auto &g=core[a].e[i];auto &A=E[g.h][g.a];
                for(int l=0;l<q;l++)for(int k=0;k<q;k++)
                    X.a[l][k]+=A.a[g.perm[l]][g.perm[k]];
            }
            H[a]=X;
        }
        merge(H,C,R.full);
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

    struct Mix{
        int len=0;
        const Record *v[40];
        double w[40];
        void add(Tangent& X,int k) const{for(int j=0;j<len;j++)X.add(w[j],v[j]->full[k]);}
    };
    double upper(const Tangent &X,const Tangent &D0,double start){
        if(accept0(start,X,D0))return start;
        double a=start,b=a+.01;
        for(;;){
            ensure(b<1000.,15);
            if(accept0(b,X,D0))break;
            b=a+2.*(b-a);
        }
        while(b-a>.00008){
            double m0=.5*(a+b);
            if(accept0(m0,X,D0))b=m0;else a=m0;
        }
        return b;
    }

    double run(const Record&A,const Record &R,const Mix &mix,double h,double *detail=nullptr){
        double best=0.;
        int where=0;
        for(int i=0;i<int(rhs.size());i++){
            Tangent X=A.full[i];X.add(-h,R.full[i]);mix.add(X,i);
            double last=best;
            best=upper(X,rhs[i],last);
            if(best>last)where=i;
            if(i+1==int(lo.size())&&detail)detail[0]=best;
        }
        if(detail){detail[1]=best;detail[2]=where;}
        return best+guard;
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
        ensure(f==3176);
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
                b[j]=real0(4.);h[j]=real0(4.);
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
