// Integer positivity checks, with downward-rounded Schur complements.
// Input contains only integer tensors produced by generator.py.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <array>
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
using Int=int64_t;
void check(bool a){if(!a){fprintf(stderr,"Integer positivity test failed\n");exit(2);}}
Int one(){Int v;check(fread(&v,sizeof(v),1,stdin)==1);return v;}
vector<Int> readv(int n,Int m=500000000000LL){
    check(n>=1&&n<6000000);
    vector<Int> v(n);
    check(fread(v.data(),sizeof(Int),n,stdin)==size_t(n));
    for(Int a:v)check(a>=-m&&a<=m);
    return v;
}
constexpr Int scale=1000000;
Int floorfrac(Int a,Int b){return a>=0?a/b:-1-((-1-a)/b);}
using Mat=array<Int,64>;
bool ok(const Mat& X,const Int*D,Int goal,int n){
    Mat A;
    check(0<=goal&&goal<=500*scale);
    // D in units 10^-8, X in units 10^-6
    for(int i=0;i<n;i++)for(int j=i;j<n;j++)
        A[i*n+j]=floorfrac(goal*D[i*n+j],100000000)-X[i*n+j]-(i==j?n:0);
    for(int i=0;i<n;i++){
        Int d=A[i*n+i];
        if(d<=0||d>2500000000LL)return false;
        for(int j=i+1;j<n;j++){
            if(abs(A[i*n+j])>2500000000LL)return false;
        }
        for(int j=i+1;j<n;j++)for(int k=j;k<n;k++){
            Int v=floorfrac(-A[i*n+j]*A[i*n+k],d);
            // Values beyond this bound cannot be needed for acceptance.
            if(abs(v)>20000000000LL)return false;
            A[j*n+k]+=v-(j==k?n:0);
        }
    }
    return true;
}
int main(){
    int n=int(one()),P=int(one()),W=int(one()),K=int(one()),J=int(one());
    check(5<=n&&n<=8&&1<=P&&P<=1200&&1<=W&&W<=600&&1<=K&&K<=28&&1<=J&&J<=28);
    auto D=readv(P*n*n,3500000000LL);
    auto s=readv(W,1000000LL);
    Int peak=0;long long calls=0;
    for(int k=0;k<K;k++){
        // P x W x n x n constant part, P x J x n x n chord and reference
        auto A=readv(P*W*n*n),B=readv(P*J*n*n),C=readv(P*J*n*n);
        for(int p=0;p<P;p++)for(int w=0;w<W;w++)for(int j=0;j<J;j++){
            Mat X;
            int a=(p*W+w)*n*n,b=(p*J+j)*n*n;
            for(int u=0;u<n;u++)for(int v=u;v<n;v++){
                int i=u*n+v;
                X[i]=floorfrac((A[a+i]+C[b+i])*scale+B[b+i]*s[w],1000000000);
            }
            const Int* R=&D[p*n*n];
            calls++;
            if(ok(X,R,peak,n))continue;
            Int l=peak,r=500*scale;
            while(l+1000<r){
                Int m=(l+r)/2;
                if(ok(X,R,m,n))r=m;
                else l=m;
            }
            check(ok(X,R,r,n));
            peak=r;
        }
    }
    printf("%lld %lld\n",(long long)peak,calls);
}
