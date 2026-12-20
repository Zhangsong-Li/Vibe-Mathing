// Directed finite-channel bounds for the Poisson Potts recursion.
// Compile with a C++17 compiler supporting unsigned __int128.
// The Python driver constructs the exact integer inputs. See the note.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

using U = std::uint64_t;
using I = std::int64_t;
using Z = unsigned __int128;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid parameter or invariant failure");
}
static U factorial(unsigned q) {
    U r=1;
    for (unsigned i=2; i<=q; ++i) r*=i;
    return r;
}
template<class T, size_t Q> T mass(const std::array<T,Q>& a) {
    T s=0;
    for (auto x:a) s+=x;
    return s;
}
template<class T, size_t Q> void sort_row(std::array<T,Q>& v) {
    if constexpr(Q==3) {
        if (v[1]>v[0]) std::swap(v[0],v[1]);
        if (v[2]>v[1]) std::swap(v[1],v[2]);
        if (v[1]>v[0]) std::swap(v[0],v[1]);
    } else std::sort(v.begin(),v.end(),std::greater<T>());
}

// Each vector is the joint mass of a posterior orbit, in units 1/W.
// The uniform permutation of its entries is kept as part of the output.
template<unsigned Q> struct Recursion {
    using Row=std::array<U,Q>;
    using Big=std::array<Z,Q>;
    using Law=std::vector<Row>;
    using Grid=std::array<unsigned,Q>;
    struct Cell {Big sum{}; Grid shape{};};
    U W, den, jfac;
    I num;
    std::vector<U> weights;
    std::vector<unsigned> resolutions;
    bool upper;
    unsigned grouping;
    std::vector<Cell> cells;
    std::vector<int> map;

    U total(const Law& a) const {
        Z s=0;
        for (auto &z:a) s+=mass(z);
        require(s<=W);
        return U(s);
    }
    void add(Law& a,U w,bool perfect) {
        if (!w) return;
        Row v{};
        if (perfect) v[0]=w;
        else {require(w%Q==0); v.fill(w/Q);}
        a.push_back(v);
    }
    // A posterior atom, propagated across one edge. The common
    // new denominator, in addition to W, is Q*den.
    Row edge(const Row& a) const {
        const U m=mass(a);
        Row b{};
        for (unsigned i=0;i<Q;++i){
            // num >= -den/(Q-1), so the difference is nonnegative.
            b[i]=num>=0 ? (den-U(num))*m+Q*U(num)*a[i]
                        : (den+U(-num))*m-Q*U(-num)*a[i];
        }
        require(mass(b)==Q*den*m);
        sort_row(b);
        return b;
    }
    // Direct addressing by sorted lattice composition, omitting its
    // first coordinate. Only touched bins have a vector of 128-bit sums.
    Cell& cell(Grid g,unsigned h) {
        sort_row(g);
        U k=0;
        for (unsigned i=1;i<Q;++i) k=(h+1)*k+g[i];
        if (map[k]<0) {
            map[k]=int(cells.size());
            cells.emplace_back();
            cells.back().shape=g;
        }
        return cells[size_t(map[k])];
    }
    static unsigned quotient(Z a,Z b,unsigned h) {
        // A numerical proposal followed by exact correction. The result
        // is floor(a/b) and satisfies 0<=a<=h*b.
        unsigned j=std::min(h,unsigned(double(a)/double(b)));
        while (Z(j)*b>a) --j;
        while (Z(j+1)*b<=a) ++j;
        return j;
    }
    void deposit(Big c,unsigned h,U multiplicity) {
        sort_row(c);
        Z L=mass(c);
        if (!L) return;
        Z cum=0;
        Grid g{};
        unsigned prev=0;
        if (!upper) {
            // A corner-adapted grouping for rare, very confident colors.
            // Numerical bin choice never affects validity. Only the sums
            // of the original integer vectors enter the lower certificate.
            if (grouping) {
                g[0]=h;
                for (unsigned i=1;i<Q;++i) {
                    double p=double(c[i])/double(L);
                    double v=std::sqrt(std::sqrt(p));
                    double y=(grouping==1)?p+.4*v:(grouping==2?v:
                              std::min(.99999,p+.2*v+.28*std::sqrt(v)));
                    g[i]=std::min(h,unsigned(h*y));
                }
                auto& b=cell(g,h);
                for (unsigned i=0;i<Q;++i) b.sum[i]+=c[i]*multiplicity;
                return;
            }
            // Any grouping of sorted rows is valid for the lower bound.
            // Use rounded cumulative sums to keep nearby rows together.
            for (unsigned i=0;i<Q-1;++i) {
                cum+=c[i];
                unsigned cur=quotient(h*cum+L/2,L,h);
                g[i]=cur-prev;
                prev=cur;
            }
            g[Q-1]=h-prev;
            auto& b=cell(g,h);
            for (unsigned i=0;i<Q;++i) b.sum[i]+=c[i]*multiplicity;
            return;
        }
        // Upper rounding. Sweep the common random rounding offset,
        // using the exact lengths of its intervals, with denominator L.
        std::array<std::pair<Z,unsigned>,Q-1> jumps{};
        for (unsigned i=0;i<Q-1;++i) {
            cum+=c[i];
            unsigned cur=quotient(h*cum,L,h);
            g[i]=cur-prev;
            prev=cur;
            jumps[i]={h*cum-Z(cur)*L,i};
        }
        g[Q-1]=h-prev;
        std::sort(jumps.begin(),jumps.end(),[](auto x,auto y){
            if (x.first!=y.first) return x.first>y.first;
            return x.second>y.second;
        });
        Z last=L;
        for(auto [r,i]:jumps) {
            if (last>r) cell(g,h).sum[0]+=(last-r)*multiplicity;
            last=r;
            if (!r) break;
            // In a tie, the larger index jumps first.
            require(g[i+1]>0);
            ++g[i];
            --g[i+1];
        }
        if (last) cell(g,h).sum[0]+=last*multiplicity;
    }
    // Product of a propagated law (mass W, extra denominator Q*den)
    // and a subprobability law (mass <= W). Sorted rows quotient out
    // one permutation, leaving Q! relative permutations.
    Law product(const Law& a,const Law& b,unsigned h) {
        cells.clear();
        U cap=1;
        for (unsigned j=1;j<Q;++j) cap*=h+1;
        require(cap<=30000000);
        map.assign(size_t(cap),-1);
        const Z D=Z(W)*den*jfac;
        for (auto y:b) {
            U copies=1;
            for (unsigned j=1,run=1;j<Q;++j) {
                run=(y[j]==y[j-1]) ? run+1:1;
                copies*=run;
            }
            do {
                for (const auto& x:a) {
                    Big c{};
                    for (unsigned i=0;i<Q;++i) c[i]=Z(x[i])*y[i];
                    deposit(c,h,copies);
                }
            } while(std::prev_permutation(y.begin(),y.end()));
        }
        Law out;
        Z sum=0;
        for(const auto& bin:cells) {
            Z C=mass(bin.sum);
            sum+=C;
            Row v{};
            if (upper) {
                U units=U(C/(h*D));
                if (!units) continue;
                for (unsigned j=0;j<Q;++j) v[j]=units*bin.shape[j];
            } else {
                // Round the orbit mass down to a multiple of Q. Shrink
                // each adjacent gap enough that the normalized vector
                // is majorized by the exact mean posterior of its bin.
                U units=U(C/(Q*D));
                if (!units) continue;
                U base=units;
                for (unsigned j=1;j<Q;++j) {
                    U gap=U((bin.sum[j-1]-bin.sum[j])/(Q*D));
                    if (gap) --gap;
                    require(j*gap<=base);
                    base-=j*gap;
                    for(unsigned i=0;i<j;++i) v[i]+=Q*gap;
                }
                for (auto& x:v) x+=base;
                require(mass(v)==Q*units);
            }
            out.push_back(v);
        }
        const U target=total(b);
        require(sum==Z(target)*D);
        const U done=total(out);
        require(done<=target);
        add(out,target-done,upper);
        return out;
    }
    void run(unsigned depth,U strength) {
        Law state;
        if (upper) add(state,W,true);
        else {
            Row p{};
            p.fill((W-strength)/Q);
            p[0]+=strength;
            state.push_back(p);
        }
        report(state,0);
        for (unsigned level=1;level<=depth;++level) {
            Law a;
            for (const auto& x:state) a.push_back(edge(x));
            Law cur;
            for (int j=int(weights.size())-1;j>=0;--j) {
                if (!cur.empty()) cur=product(a,cur,resolutions[size_t(j)]);
                add(cur,weights[size_t(j)],false);
            }
            add(cur,W-total(cur),upper);
            // Identical posterior vectors up to scale can be merged
            // without any loss. This is common for erasures.
            std::sort(cur.begin(),cur.end(),[](const Row& x,const Row& y){
                U m=mass(x), n=mass(y);
                for (unsigned i=0;i<Q;++i) {
                    Z a=Z(x[i])*n,b=Z(y[i])*m;
                    if (a!=b) return a<b;
                }
                return false;
            });
            state.clear();
            for (const auto& x:cur) {
                bool same=!state.empty();
                if (same) {
                    auto& y=state.back();
                    U m=mass(x), n=mass(y);
                    for (unsigned i=0;i<Q;++i) same&=Z(x[i])*n==Z(y[i])*m;
                    if (same) for (unsigned i=0;i<Q;++i) y[i]+=x[i];
                }
                if (!same) state.push_back(x);
            }
            require(total(state)==W);
            report(state,level);
        }
    }
    void report(const Law& law,unsigned level) {
        std::cout<<(upper?'U':'L')<<' '<<level<<' '<<law.size()<<'\n';
        for (auto& row:law) {
            for (U a:row) std::cout<<a<<' ';
            std::cout<<'\n';
        }
        std::cout<<std::flush;
    }
};

template<unsigned Q> void go(unsigned depth,unsigned m,U W,I num,U den,U seed,bool upper) {
    Recursion<Q> solver;
    solver.W=W;
    solver.num=num;
    solver.den=den;
    solver.jfac=factorial(Q);
    solver.upper=upper;
    std::cin>>solver.grouping;
    require(bool(std::cin) && solver.grouping<=3);
    require(W>0 && W<=(1ULL<<42) && W%Q==0 && seed>0 && seed<=W && seed%Q==0);
    require(0<den && den<=100000000 && num>=-I(den/(Q-1)) && num<=I(den));
    require(Z(den)*W*Q*2<=Z(std::numeric_limits<U>::max()));
    U total=0;
    for (unsigned j=0;j<m;++j) {
        U a;
        unsigned h;
        std::cin>>a>>h;
        require(bool(std::cin) && a%Q==0 && a<=W-total && h>=1 && h<=1000);
        require(Z(den)*solver.jfac*W*W<(Z(1)<<124));
        total+=a;
        solver.weights.push_back(a);
        solver.resolutions.push_back(h);
    }
    solver.run(depth,seed);
}
int main() {
    try {
        unsigned q,n,m,upper;
        U W,den,seed;
        I num;
        std::cin>>q>>n>>m>>W>>num>>den>>seed>>upper;
        require(bool(std::cin) && n<=10000 && m>=1 && m<=10000 && upper<=1);
        switch(q) {
          case 3: go<3>(n,m,W,num,den,seed,upper); break;
          case 4: go<4>(n,m,W,num,den,seed,upper); break;
          case 5: go<5>(n,m,W,num,den,seed,upper); break;
          case 6: go<6>(n,m,W,num,den,seed,upper); break;
          default: throw std::runtime_error("use q in {3,4,5,6}");
        }
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
