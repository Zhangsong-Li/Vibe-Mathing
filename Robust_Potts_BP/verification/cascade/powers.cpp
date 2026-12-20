#include "double.hpp"
// Uniform-prior moments H_k = E sum w_i^k,
// B_{kj} = E sum_{i!=l} w_i^k w_l^j.
using Row=Mesh2::Arr<16>;
long long get(const Mesh2& m,const vector<Row>& V,int k,int j){
    double s=0.;
    for(int i=m.L;i<=m.H;i++){
        auto &x=V[i-m.L];
        double z=m.w[i-m.L]*x[k]*x[j];
        for(int a=2;a<q;a++)z*=x[0];
        s+=z;
    }
    double t=(k+j)*(k+j-1.);
    for(int a=1;a<=j;a++)t=t*a/(k+a);
    s*=j?(q-1.)*t:t;
    check(s>=0.&&s<1.001,60);
    return (long long)(s*1.e10);
}
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    int t,s,u,r;
    while(scanf("%d%d%d%d",&t,&s,&u,&r)==4){
        Mesh2 m;
        m.init(t,s,u,r,.18,43.);
        vector<Row> V;
        m.calc<16>(1.,V);
        for(int k:{2,3,12,13,14,15,16})printf("%lld ",get(m,V,k,0));
        for(int k:{12,13})for(int j:{2,3})printf("%lld ",get(m,V,k,j));
        puts("");fflush(stdout);
    }
}
