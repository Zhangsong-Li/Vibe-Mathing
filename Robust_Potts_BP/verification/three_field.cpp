// Integer matrix verifier for Appendix I.
// Compile with c++ -O3 -std=c++17 three_field.cpp -o three_field.
// The Python driver performs the coverage, moment and scalar checks.
// Fixed-width integer arithmetic modulo 2^(64*WORDS).
// Two's-complement input and output. See the proof for the absolute bound.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>
using U64=std::uint64_t;
using I64=std::int64_t;
using U128=unsigned __int128;
using I128=__int128;
constexpr int WORDS=11;
static void require(bool cond, const char* message) {
    if (!cond){std::cerr<<"failed: "<<message<<"\n";std::exit(1);}
}
struct Big {
    U64 z[WORDS];
    Big()=default;
    Big(I64 i) {
        z[0]=static_cast<U64>(i);
        for(int k=1;k<WORDS;k++)z[k]=i<0?~U64(0):0;
    }
    bool negative() const {return (z[WORDS-1]>>63)!=0;}
    bool zero() const {
        U64 x=0;
        for(int j=0;j<WORDS;j++)x|=z[j];
        return !x;
    }
    bool small() const {
        U64 x=0;
        for(int j=1;j<WORDS;j++)x|=z[j];
        return !x;
    }
    Big operator-() const {
        Big t;
        U128 c=1;
        for(int k=0;k<WORDS;k++){
           c+=~z[k];t.z[k]=static_cast<U64>(c);c>>=64;
        }
        return t;
    }
    inline void addmul(const Big& b,U64 m){
        U64 c=0;
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for(int j=0;j<WORDS;j++){
            U128 t=static_cast<U128>(b.z[j])*m+z[j]+c;
            z[j]=static_cast<U64>(t);c=static_cast<U64>(t>>64);
        }
    }
    inline void add(const Big& b){
        U128 t=0;
        for(int j=0;j<WORDS;j++){
            t+=static_cast<U128>(z[j])+b.z[j];
            z[j]=static_cast<U64>(t);t>>=64;
        }
    }
    void addtimes(const Big& b,const Big& m){
        if (m.small()){addmul(b,m.z[0]);return;}
        for(int i=0;i<WORDS;i++)if(m.z[i]){
            U64 c=0;
            for(int j=0;j<WORDS-i;j++){
                U128 t=U128(b.z[j])*m.z[i]+z[i+j]+c;
                z[i+j]=static_cast<U64>(t);c=static_cast<U64>(t>>64);
            }
        }
    }
    Big& operator+=(const Big& t){ add(t);return *this;}
    friend Big operator*(const Big& x,const Big& y){
        Big t{};t.addtimes(x,y);return t;
    }
    Big& operator*=(const Big& t){return *this=*this*t;}
    int bits() const {
        require(!negative(),"unsigned length");
        for(int j=WORDS-1;j>=0;j--)if(z[j])return (j+1)*64-__builtin_clzll(z[j]);
        return 0;
    }
    I64 value(int e)const {
        if(zero())return 0;
        if(negative())return -(-*this).value(e);
        require(bits()<=e+58,"normalized coefficient length");
        int j=e/64,k=e%64;
        if(j>=WORDS)return 1;
        U64 u=z[j]>>k;
        if(k && j<WORDS-1) u|=z[j+1]<<(64-k);
        return std::max<I64>(1,static_cast<I64>(u));
    }
};

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>
#include <chrono>
#include <string>

using std::vector;
using std::array;

// Unnormalized homogeneous coefficients in sorted chambers. The index
// ix(i,j) represents the exponents (i-j,j,n-i). The two degree indices
// n,m are for P and w respectively.
using R=Big;
using namespace std;
int num(int x){return (x+1)*(x+2)/2;}
int ix(int n,int m){return (n*(n+1))/2+m;}
struct Poly {
    int n,m;
    vector<R> a;
    explicit Poly(int i=0,int j=0):n(i),m(j),a(num(i)*num(j)){}
    R& operator()(int i,int j,int r,int s) {return a[ix(i,j)*num(m)+ix(r,s)];}
    Poly& plus(const Poly &other,R k=1) {
        if(n!=other.n||m!=other.m){
            cerr<<"incompatible sum "<<n<<" x "<<m<<" with "<<other.n<<" x "<<other.m<<endl;
            abort();
        }
        if(k.z[0]==1&&k.small()){for(size_t s=0;s<a.size();s++)a[s].add(other.a[s]);}
        else for(size_t s=0;s<a.size();s++)a[s].addtimes(other.a[s],k);
        return *this;
    }
    Poly& scale(R k) {for(auto& x:a)x*=k;return *this;}
    Poly& grow(int p,int w);
};
Poly operator+(Poly p,const Poly &q){return p.plus(q);}
Poly operator-(Poly p,const Poly &q){return p.plus(q,-1);}
Poly operator*(R s,Poly p){return p.scale(s);}
Poly operator*(const Poly&A,const Poly&B){
    if (A.a.size()<B.a.size()) return B*A;
    Poly O(A.n+B.n,A.m+B.m);
    int M=num(A.m),N=num(O.m),nb=num(B.m);
    for(int i=0,b=0;i<=B.n;i++)for(int j=0;j<=i;j++,b++)
    for(int r=0,c=0;r<=B.m;r++)for(int s=0;s<=r;s++,c++){
        R t=B.a[b*nb+c];
        if(t.zero()) continue;
        bool fast=t.small();
        for(int k=0,d=0;k<=A.n;k++)for(int l=0;l<=k;l++,d++){
            const R* src=A.a.data()+d*M;
            R* dst=O.a.data()+ix(k+i,j+l)*N;
            if(r==0){
                if(fast) for(int z=0;z<M;z++)dst[z].addmul(src[z],t.z[0]);
                else for(int z=0;z<M;z++)dst[z].addtimes(src[z],t);
            }else{
                for(int e=0;e<=A.m;e++){
                    const R* x=src+ix(e,0);
                    R* y=dst+ix(e+r,s);
                    if(fast) for(int z=0;z<=e;z++)y[z].addmul(x[z],t.z[0]);
                    else for(int z=0;z<=e;z++)y[z].addtimes(x[z],t);
                }
            }
        }
    }
    return O;
}
Poly sq(const Poly& x){return x*x;}
Poly con(R t=1){Poly p;p.a[0]=t;return p;}
Poly coord(int h,bool w){
    Poly p(!w,w);
    for(int i=0;i<3;i++)
        p.a[i==2?0:i+1]=(i>=h?1:0);
    return p;
}
Poly all(bool w){
    Poly p(!w,w);p.a={3,1,2};return p;
}
Poly& Poly::grow(int p,int w){
    if(p<n||w<m){cerr<<"bad grow "<<n<<" "<<m<<" to "<<p<<" "<<w<<endl;abort();}
    while(n<p)*this=*this*all(false);
    while(m<w)*this=*this*all(true);
    return *this;
}
using V=array<Poly,3>;
const int T[2][3]={{1,-1,0},{0,1,-1}};
const int ij[3][2]={{0,0},{0,1},{1,1}};
Poly dot(const V& x,int i){return T[i][0]*x[0]+T[i][1]*x[1]+T[i][2]*x[2];}
Poly dot(const V& x,const V& y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];}
Poly sqsum(const V& x){return dot(x,x);}
Poly total(const V& x){return x[0]+x[1]+x[2];}
Poly diag(const V& x,int i,int j){
    return T[i][0]*T[j][0]*x[0]+T[i][1]*T[j][1]*x[1]+T[i][2]*T[j][2]*x[2];
}
template<typename F> V triple(F f){return {f(0),f(1),f(2)};}
V rot(V x,int h){
    array<int,3> u{0,1,2};
    for(int j=0;j<h;j++)next_permutation(u.begin(),u.end());
    return {x[u[0]],x[u[1]],x[u[2]]};
}


using Theta=array<I64,9>;
struct Unit {
    I64 v[31];
    I64& operator[](int i){return v[i];}
    I64 operator[](int i)const{return v[i];}
};
constexpr int SUPPORT=42;
// Each unrounded column uses the common factor 36*d^35, where d
// is the denominator of g=n/d. The slope column uses an additional
// factor 2^SUPPORT up to the final conversion to signed words.
// Optional test mode evaluates every full polynomial at two integer
// points, reduced modulo a prime and before the column conversion.
// The independent Python test uses the probabilistic formulas directly.
static U64 residue(const Big& z){
    constexpr U64 prime=1000000007;
    if(z.negative())return (prime-residue(-z))%prime;
    U64 a=0;
    for(int h=WORDS-1;h>=0;h--){
        U128 t=(U128(a)<<64)+z.z[h];
        a=static_cast<U64>(t%prime);
    }
    return a;
}
static vector<U64> powers(int n,int a,int b,int c){
    constexpr U64 prime=1000000007;
    vector<U64> x(num(n));
    for(int i=0;i<=n;i++)for(int j=0;j<=i;j++){
        U64 t=1;
        for(int h=0;h<i-j;h++)t=t*a%prime;
        for(int h=0;h<j;h++)t=t*b%prime;
        for(int h=0;h<n-i;h++)t=t*c%prime;
        x[ix(i,j)]=t;
    }
    return x;
}
static U64 eval(const Poly& a,const vector<U64>& p,const vector<U64>& w){
    constexpr U64 prime=1000000007;
    U64 s=0;
    for(int i=0;i<num(a.n);i++)for(int j=0;j<num(a.m);j++){
        U64 t=residue(a.a[i*num(a.m)+j]);
        s=(s+(t*p[i]%prime)*w[j])%prime;
    }
    return s;
}
static vector<Unit> compute(int n,int d,int N,int M,const vector<Theta>& slopes, bool debug=false){
    require(0<=n&&n<=d&&d<=1000,"channel");
    require(N>=38&&M>=32&&N+M<=84,"degrees");
    require(int(slopes.size())==num(M),"supports");
    Poly one=all(false),ww=all(true);
    V p=triple([&](int i){return coord(i,false);});
    V r=triple([&](int i){return 3*p[i];});
    V w=triple([&](int i){return coord(i,true);});
    V X=triple([&](int i){return r[i]-one;});
    V f=triple([&](int i){return d*one+n*X[i];});
    array<Poly,6> z;
    for(int j=0;j<6;j++)z[j]=dot(f,rot(w,j));
    auto expand=[&](Poly Q,int skip=-1){
        for(int j=0;j<6;j++)if(j!=skip)
            for(int k=0;k<5;k++)Q=Q*z[j];
        return Q;
    };
    auto mult=[&](Poly Q,int drop=-1){
        for(int j=0;j<3;j++)if(j!=drop){Q=Q*r[j];Q=Q*f[j];}
        return Q;
    };
    auto start=chrono::steady_clock::now();
    auto log=[&](string s){if(debug)cerr<<s<<" "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;};
    I64 dd=I64(d)*d,ddd=dd*d;
    int rows=num(N)*num(M+1);
    vector<int> sh(rows);
    vector<Unit> result(rows);
    // Retain a common local scale for all the columns at a monomial.
    // Each discarded part has magnitude at most one unit. The conversion
    // preserves exact zeros, including those at boundary coefficients.
    auto emit=[&](int ind,Poly vec,int e=0){
        vec.grow(N,M+1);
        if(debug){
            cout<<ind<<" "<<eval(vec,powers(N,1,2,1),powers(M+1,2,1,2))
                <<" "<<eval(vec,powers(N,3,1,2),powers(M+1,1,3,1))<<"\n";
        }
        for(int k=0;k<rows;k++)result[k][ind]=vec.a[k].value(sh[k]+e);
    };
    Poly D=expand(con());
    Poly DD=mult(D);
    auto var=[&](const V& U){
        return sq(U[0]-U[1])+sq(U[1]-U[2])+sq(U[2]-U[0]);
    };
    Poly VW=var(w),VP=var(p);
    Poly Dv=D*VW;
    Poly V3=mult(Dv);
    {
        Poly sc=36*dd*DD;sc.grow(N,M+1);
        for(int h=0;h<3;h++){
            Poly P=mult(D,h);P.scale(36*ddd);P.grow(N,M+1);sc.plus(P);
        }
        for(int j=0;j<rows;j++)sh[j]=max(0,sc.a[j].bits()-48);
    }
    // 0 = D*V, 1 = D*V*V(P), 2-7 are D*V times X or the rank-one
    // term, 8-13 are the two parts of the entropy bound in each color.
    // 14 = D and column 15 is the supporting-plane contribution.
    emit(14,36*dd*DD);
    emit(0,18*dd*V3);
    emit(1,9*dd*(V3*VP));
    for(int b=0;b<3;b++){
        int i=ij[b][0],j=ij[b][1];
        emit(2+2*b,18*dd*(V3*diag(X,i,j)));
        emit(3+2*b,6*dd*(V3*(dot(X,i)*dot(X,j))));
    }
    for(int i=0;i<3;i++){
        auto small=mult(Dv,i);
        emit(8+2*i,(-18*ddd)*(small*r[i]*X[i]));
        emit(9+2*i,(18*ddd)*(small*sq(X[i])));
    }
    {
        Poly ph(N,M+1);
        for(int h=0;h<3;h++){
            Poly LP=18*dd*(DD*sq(w[h]-w[(h+1)%3]));LP.grow(N,M);
            for(int a=0;a<num(N);a++)
                for(int b=0;b<=M;b++)for(int c=0;c<=b;c++){
                    int k=ix(b,c);
                    Big &u=LP.a[a*num(M)+k];
                    if (u.zero())continue;
                    require(!u.negative(),"negative pair weight");
                    int pos[3]={ix(b+1,c),ix(b+1,c+1),k};
                    for(int h1=0;h1<3;h1++){
                        I64 t=slopes[k][3*h+h1];
                        require(-(I64(1)<<60)<t&&t<(I64(1)<<60),"slope overflow");
                        Big& z0=ph.a[a*num(M+1)+pos[h1]];
                        if (t<0)z0.addmul(-u,static_cast<U64>(-t));
                        else z0.addmul(u,static_cast<U64>(t));
                    }
                }
        }
        emit(15,std::move(ph),SUPPORT);
    }
    D=Poly();DD=Poly();Dv=Poly();V3=Poly();
    log("scalar");
    // 16-30 are three packed entries, each containing four polynomial
    // differences C-U and the entropy score term. All include D.
    for(int b=0;b<3;b++){
        int i=ij[b][0],j=ij[b][1];
        int h0=i==j?2:-1;
        array<Poly,5> A;
        for(auto &a:A)a=Poly(32,31);
        array<Poly,4> U{con(6*dd*h0),(6*I64(d)*n)*diag(X,i,j),
            (2*I64(n)*n)*(dot(X,i)*dot(X,j)),(3*I64(n)*n*h0)*VP};
        for(int k=0;k<6;k++){
            V wk=rot(w,k);
            V y=triple([&](int l){return f[l]*wk[l];});
            V t=triple([&](int l){return 3*y[l]-z[k];});
            auto HH=[&](int h){
                return triple([&](int l){return T[h][l]*(wk[l]*z[k])-y[l]*dot(wk,h);});
            };
            V u=HH(i),v=HH(j);
            Poly H=dot(u,v),zz=sq(z[k]),z4=sq(zz),z5=z4*z[k];
            array<Poly,5> J{(54*ddd)*(H*zz),
                 (54*ddd)*(z[k]*total(triple([&](int l){return u[l]*v[l]*t[l];}))),
                 (162*ddd)*(dot(u,y)*dot(v,y)),(9*ddd)*(H*sqsum(t)),
                 (18*ddd)*(dot(wk,i)*dot(wk,j)*z4)};
            for(int m=0;m<5;m++){
                J[m].grow(7,6);
                if(m<4)J[m].plus((z5*U[m]).grow(7,6),-1);
                A[m].plus(expand(J[m],k));
            }
        }
        for(int m=0;m<5;m++)emit(16+5*b+m,mult(A[m]));
        log("matrix "+to_string(b));
    }
    // Remove uniform and linear w coefficients, known separately.
    std::size_t used=0;

    for(int k=0;k<rows;k++){
        if(k%num(M+1)<3)continue;
        Unit& p=result[k];
        if(p[0]==0&&p[14]==0&&p[9]==0&&p[11]==0&&p[13]==0){
            for(auto e:p.v)require(e==0,"unexpected boundary term");
            if(!debug)continue;
        }
        result[used++]=p;
    }
    result.resize(used);
    return result;
}


static I64 magnitude(I64 a){return a<0?-a:a;}
static I128 wide(I128 a){return a<0?-a:a;}
struct Weights{
    I64 a[13];
    I64 operator[](int i)const{return a[i];}
    I64 cap=0;
    void prep(){
        for(auto x:a) {
            require(x>-(I64(1)<<58)&&x<(I64(1)<<58),"control magnitude");
            cap+=magnitude(x);
        }
    }
};
static bool psd(I128 a,I128 b,I128 c,I128 e){
    a-=e;c-=e;b=wide(b)+e;
    if(a<=0||c<=0)return false;
    U64 hi=static_cast<U64>((a|b|c)>>62);
    int h=hi?64-__builtin_clzll(hi):0;
    // Shift the lower diagonal entries down and the upper absolute
    // off-diagonal entry up, so the final products fit in 128 bits.
    I128 ab=(b>>h)+1;
    return (a>>h)*(c>>h)>ab*ab;
}
static bool check(const Unit& x,const Weights& w,I128 err){
    auto f=[&](int k,int j)->I128{return I128(x[k])*w[j];};
    I128 h[3];
    for(int k=0;k<3;k++)h[k]=f(8+2*k,4)+f(9+2*k,5);
    I128 a=f(0,0)+f(1,1)+f(14,6)+f(15,7);
    I128 p[3]={a*2+h[0]+h[1],-a-h[1],a*2+h[1]+h[2]};
    for(int b=0;b<3;b++){
        p[b]+=f(2+2*b,2)+f(3+2*b,3);
        for(int j=0;j<5;j++)p[b]+=f(16+5*b+j,8+j);
    }
    if(psd(p[0],p[1],p[2],err))return true;
    if(x[0])return false;
    // Exceptional rank-one or zero coefficient. Zero is encoded exactly.
    bool off=false;
    for(int j=0;j<8;j++){
        if(x[j])off=true;
    }
    if(off||x[14]||x[15])return false;
    for(int j=16;j<=30;j++)if(x[j]&&w[8+(j-16)%5]){
        // If the only possible entry is the second diagonal.
        for(int k=16;k<26;k++)if(x[k]&&w[8+(k-16)%5])return false;
        for(int k=8;k<12;k++)if(x[k]&&w[4+(k%2)])return false;
        return p[2]>err;
    }
    for(int k=0;k<3;k++){
        if(h[k]>err)continue;
        if((x[8+2*k]&&w[4])||(x[9+2*k]&&w[5]))return false;
    }
    return true;
}
// Input is one parameter band prepared by verify_three_positive.py.
int main(int argc,char **argv){
    if(argc==2&&string(argv[1])=="--selftest"){
        vector<Theta> q(num(32));
        for(auto& a:q)for(int j=0;j<9;j++)a[j]=I64(1+j%3)<<SUPPORT;
        compute(7,10,38,32,q,true);
        return 0;
    }
    int n,d,N,M,c;
    if(!(cin>>n>>d>>N>>M>>c))return 1;
    require(38<=N&&32<=M&&N<=52&&M<=46&&N+M<=84&&0<c&&c<=5000,"dimensions");
    vector<Theta> slopes(num(M));
    for(auto &h:slopes)for(auto &t:h)cin>>t;
    vector<Weights> weights(c);
    for(auto &w:weights){
        for(auto &x:w.a)cin>>x;
        w.prep();
    }
    require(bool(cin),"input");
    auto C=compute(n,d,N,M,slopes);
    std::size_t positive=0;
    for(std::size_t k=0;k<C.size();k++){
        const Unit& x=C[k];
        require(x[0]>=0&&x[14]>=0,"negative normalizer");
        if(x[0])positive++;
        I64 sum=0;
        for(auto j:x.v)sum+=magnitude(j);
        for(int j=0;j<c;j++){
            auto &w=weights[j];
            // Both multipliers and columns have rounding radius one.
            I128 e=I128(2)*sum+I128(8)*w.cap+128;
            if(!check(x,w,e)){
                cerr<<"failure at index "<<k<<" and control "<<j<<endl;
                for(auto t:x.v)cerr<<t<<" ";
                cerr<<endl;
                for(auto t:w.a)cerr<<t<<" ";
                cerr<<endl;
                return 1;
            }
        }
    }
    require(positive!=0,"empty test");
    cout<<C.size()<<" "<<c<<" "<<(C.size()*c)<<endl;
}
