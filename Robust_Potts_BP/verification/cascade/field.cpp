// Dual Fisher test on boxes of sorted priors.
#include "double.hpp"
#include <map>
#include <set>
#include <climits>
using Box=array<int,5>;
using Pair=Mesh2::Arr<1>;
constexpr int N=1<<22;
struct Test {
    Mesh2 mesh;
    int B;
    double factor;
    long long calls=0,pass=0;
    map<int,vector<Pair>> grid;
    I a(int n)const{
        return 1.+(I(B)/den)*(1.-(5.*n)/N)/4.;
    }
    const vector<Pair>& get(int n) {
        auto x=grid.try_emplace(n);
        if(x.second)mesh.calc<1>(a(n),x.first->second);
        return x.first->second;
    }
    bool test(const Box& l,const Box& h){
        double lo[q],hi[q];
        const Pair *data[q];
        for(int i=0;i<q;i++){
            lo[i]=a(h[i]).a;hi[i]=a(l[i]).b;
            check(lo[i]>.001&&hi[i]<=1.26,61);
            data[i]=get(h[i]).data();
        }
        double C[q][q]={};
        for(int i=0;i<(int)mesh.w.size();i++){
            const auto &a=data[0][i],&b=data[1][i],&c=data[2][i],&d=data[3][i],&e=data[4][i];
            double w=mesh.w[i];
            C[0][1]+=w*a[1]*b[1]*c[0]*d[0]*e[0];
            C[0][2]+=w*a[1]*b[0]*c[1]*d[0]*e[0];
            C[0][3]+=w*a[1]*b[0]*c[0]*d[1]*e[0];
            C[0][4]+=w*a[1]*b[0]*c[0]*d[0]*e[1];
            C[1][2]+=w*a[0]*b[1]*c[1]*d[0]*e[0];
            C[1][3]+=w*a[0]*b[1]*c[0]*d[1]*e[0];
            C[1][4]+=w*a[0]*b[1]*c[0]*d[0]*e[1];
            C[2][3]+=w*a[0]*b[0]*c[1]*d[1]*e[0];
            C[2][4]+=w*a[0]*b[0]*c[1]*d[0]*e[1];
            C[3][4]+=w*a[0]*b[0]*c[0]*d[1]*e[1];
        }
        I G[q][q];
        for(int i=0;i<q;i++)G[i][i]=I(N)/max(h[i],1);
        for(int i=0;i<q;i++)for(int j=i+1;j<q;j++){
            I z=(I(1.000002)*C[i][j]+1.e-10)*factor;
            G[i][i]=G[i][i]-z*hi[j]/lo[i];
            G[j][j]=G[j][j]-z*hi[i]/lo[j];
            G[i][j]=G[j][i]=z;
        }
        I M[q][q];
        for(int i=1;i<q;i++)for(int j=i;j<q;j++)
            M[i][j]=G[i][j]-G[0][i]-G[0][j]+G[0][0];
        for(int i=1;i<q;i++){
            if(M[i][i].a<1.e-12)return false;
            for(int j=i+1;j<q;j++)for(int k=j;k<q;k++)
                M[j][k]=M[j][k]-M[i][j]*M[i][k]/M[i][i];
        }
        return true;
    }
    bool visit(Box l,Box h,int depth){
        // Tighten using order and total mass, with integer endpoints.
        for(int r=0;r<2;r++){
            for(int i=q-1;i>0;i--)l[i-1]=max(l[i-1],l[i]);
            for(int i=1;i<q;i++)h[i]=min(h[i],h[i-1]);
            int sum=0,up=0;
            for(int j=0;j<q;j++){sum+=l[j];up+=h[j];}
            if(sum>N||up<N)return true;
            for(int j=0;j<q;j++){
                l[j]=max(l[j],N-up+h[j]);
                h[j]=min(h[j],N-sum+l[j]); // may use tightened l[j] (weaker)
                if(h[j]<l[j])return true;
            }
        }
        calls++;
        if(test(l,h)){pass++;return true;}
        int j=0;
        double w=0.;
        for(int i=0;i<q;i++){
            double width=h[i]-l[i];
            if(width<=1.)continue;
            double val=width*(N/(double(N)-h[i]+N*(1.-B/den))+(i==0?1.8:i==1?1.:.65));
            if(val>w)w=val,j=i;
        }
        if(w==0.||depth>105||calls>1500000||grid.size()>=12000){
            fprintf(stderr,"unresolved %d after %lld calls at ",B,calls);
            for(int i=0;i<q;i++)fprintf(stderr,"%.7g/%.7g ",l[i]/double(N),h[i]/double(N));
            fprintf(stderr,"\n");
            return false;
        }
        int k=(l[j]+h[j])/2;
        Box L=l,H=h;
        L[j]=H[j]=k;
        return visit(L,h,depth+1)&&visit(l,H,depth+1);
    }
    bool run(int t,int s,int u,int r,int b,int multiplier) {
        check(50000000<=b&&b<=99800000&&100000000<=multiplier&&multiplier<=200000000,62);
        B=b;factor=(I(q*1.)*multiplier/den).b;
        mesh.init(t,s,u,r,.32,41.);
        Box l{},h{};
        for(int i=0;i<q;i++)h[i]=(N+i)/(i+1);
        l[0]=N/q;
        return visit(l,h,0);
    }
};
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    int t,s,u,r,b,a;
    while(scanf("%d%d%d%d%d%d",&t,&s,&u,&r,&b,&a)==6){
        Test X;
        auto v=X.run(t,s,u,r,b,a);
        printf("%d %lld %lld %d\n",v,X.calls,X.pass,int(X.grid.size()));
        fflush(stdout);
    }
}
