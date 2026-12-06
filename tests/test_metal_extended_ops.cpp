#include <limits>
#include "backends/metal/backend.h"
#include "graph/graph.h"
#include "kernels/cpu/gated_residual.h"
#include "kernels/cpu/ple.h"
#include "kernels/cpu/matmul/matmul.h"
#include "kernels/cpu/moe/moe.h"
#include "runtime/expert_provider.h"
#include "storage/moe_expert_cache/cache.h"
#include "storage/mapped_file.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdlib>

namespace {
int failures=0;
struct MemoryWeights final : mollm::RangeTransport {
    std::vector<uint8_t> bytes;
    uint64_t size() const override{return bytes.size();}
    const char* kind() const override{return "test-memory";}
    ReadResult do_read(uint64_t offset,void* dst,size_t n) override {
        if(offset>bytes.size() || n>bytes.size()-offset)return {false,0};
        std::memcpy(dst,bytes.data()+offset,n);return {true,n};
    }
};
struct TestProvider final : ExpertProvider {
    Tensor gate,down;
    ExpertSource gate_source,down_source;
    int hidden,inter,experts,borrows=0,releases=0,live=0;
    TestProvider(Tensor g,Tensor d,int h,int i,int e):gate(g),down(d),hidden(h),inter(i),experts(e) {
        gate_source.provider=this;down_source.provider=this;
    }
    Tensor view(Tensor t,int expert,int rows) {
        t.device={}; // This fixture exposes host-only provider views.
        int k=t.shape[1];t.shape[0]=rows;t.compute_strides();
        t.data=t.ptr<uint8_t>()+size_t(expert)*rows*k/2;
        t.nvfp4_scales+=size_t(expert)*rows*(k/16);t.nvfp4_row_scales+=expert*rows;
        return t;
    }
    bool borrow(const ExpertSource*,const ExpertSource*,int e,ExpertLease& l,bool) override {
        if(e<0 || e>=experts)return false;
        l=ExpertLease(*this,reinterpret_cast<void*>(uintptr_t(e+1)),view(gate,e,2*inter),view(down,e,hidden));++borrows;++live;return true;
    }
    bool request_many(const ExpertSource*,const ExpertSource*,const std::vector<int>&) override {return true;}
    bool retain_for_next_forward(const ExpertSource*,const ExpertSource*,const std::vector<int>&,bool) override{return true;}
    size_t resident_count(const ExpertSource*,const ExpertSource*,const std::vector<int>& ids) const override{return ids.size();}
    bool contains(const ExpertSource*,const ExpertSource*,int) const override{return true;}
    bool is_ready(const ExpertSource*,const ExpertSource*,int) const override{return true;}
    bool evict(const ExpertSource*,const ExpertSource*,int) override{return false;}
    void release_lease(void* token) noexcept override {
        // Simulate immediate cache-slot recycling after release. GPU consumers
        // must already own their copies, rather than reading this host payload.
        const int released_expert=int(reinterpret_cast<uintptr_t>(token))-1;
        for(int e=0;e<experts;++e) {
            auto g=view(gate,e,2*inter),d=view(down,e,hidden);
            // Only poison released experts; borrow() records its token below.
            if(e==released_expert) {
                std::memset(g.data,0,size_t(2*inter)*hidden/2);
                std::memset(d.data,0,size_t(hidden)*inter/2);
            }
        }
        ++releases;--live;
    }
};
Tensor dev(MetalBackend& b,Precision p,int width,int rows=1) {
    Tensor t=Tensor::create(p,MemoryType::EXTERNAL,width,rows);
    b.alloc_persistent(t,t.nbytes());return t;
}
Tensor host(std::vector<float>& v,int width,int rows) {
    return Tensor::create(Precision::FP32,MemoryType::EXTERNAL,width,rows,1,1,v.data());
}
void fill(Tensor& t) {for(size_t i=0;i<t.nelements();++i)t.ptr<float>()[i]=float(int(i%19)-9)/16;}
void check(bool ok,const char* name) {std::printf("%s %s\n",ok?"PASS":"FAIL",name);if(!ok)++failures;}
bool close(const Tensor& got,const std::vector<float>& ref,float tol=1e-5f) {
    for(size_t i=0;i<ref.size();++i)
        if(!std::isfinite(got.ptr<float>()[i]) || std::fabs(got.ptr<float>()[i]-ref[i])>tol*(1+std::fabs(ref[i]))) {
            std::fprintf(stderr,"at %zu: %g != %g\n",i,got.ptr<float>()[i],ref[i]);return false;
        }
    return true;
}
bool dot_close(const Tensor& got,const std::vector<float>& ref,const std::vector<double>& magnitude) {
    // Accumulation order changes between SIMD reductions and matrix instructions.
    // Bound error by the independently reconstructed dot's absolute term sum,
    // rather than relaxing checks around heavily cancelled output values.
    double error2=0,norm2=0;
    for(size_t i=0;i<ref.size();++i) {
        double error=std::fabs(double(got.ptr<float>()[i])-ref[i]);
        if(!std::isfinite(got.ptr<float>()[i]) || error>1e-5+2e-6*magnitude[i])return false;
        error2+=error*error;norm2+=double(ref[i])*ref[i];
    }
    return error2<=4e-12*std::max(norm2,1.0);
}
void run(MetalBackend& b,OpType op,std::vector<const Tensor*> ins,Tensor& out,
         std::vector<int> ints={},std::vector<float> floats={}) {
    GraphNode n;n.op_type=op;n.params.i32=ints;n.params.f32=floats;
    b.begin_execution();b.begin_graph();b.dispatch(n,ins,&out,nullptr);b.end_graph();
    check(!b.dispatch_failed(),"native dispatch completed");
}
}
int main(int argc,char** argv) {
    MetalBackend b(argc>2 && (std::strcmp(argv[1],"--bench-nvfp4")==0 || std::strcmp(argv[1],"--bench-group-rms")==0)?argv[2]:std::string{});if(!b.available())return 77;
    if(argc>1 && std::strcmp(argv[1],"--bench-gr-reduce")==0) {
        for(int hidden:{256,2048})for(int rows:{1,32})for(bool fused:{false,true}) {
            const int width=hidden*4;
            Tensor x=dev(b,Precision::FP32,width,rows),logits=dev(b,Precision::FP32,width,rows);
            Tensor gates=dev(b,Precision::FP32,width,rows),out=dev(b,Precision::FP32,hidden,rows);
            fill(x);fill(logits);
            GraphNode sigmoid,reduce;sigmoid.op_type=OpType::SIGMOID;reduce.op_type=OpType::GR_REDUCE;reduce.params.i32={hidden,4};
            auto batch=[&](){b.begin_execution();b.begin_graph();for(int j=0;j<100;++j) {
                if(fused) {if(!b.dispatch_sigmoid_gr_reduce(reduce,{&x,&logits},&out,nullptr))std::abort();}
                else {b.dispatch(sigmoid,{&logits},&gates,nullptr);b.dispatch(reduce,{&x,&gates},&out,nullptr);}
            }b.end_graph();};
            batch();std::vector<double> samples;
            for(int i=0;i<7;++i){auto start=std::chrono::steady_clock::now();batch();samples.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/100);}
            std::sort(samples.begin(),samples.end());
            std::printf("GR_REDUCE hidden=%d rows=%d fused=%d median_us=%.3f\n",hidden,rows,int(fused),samples[3]);
            if(b.dispatch_failed())return 1;
        }
        return 0;
    }
    if(argc>1 && std::strcmp(argv[1],"--bench-group-rms")==0) {
        for(int group:{256,1024,2048,4096})for(int rows:{1,32}) {
            const int width=group*4;
            Tensor x=dev(b,Precision::FP32,width,rows),gamma=dev(b,Precision::FP32,width),out=dev(b,Precision::FP32,width,rows);
            fill(x);fill(gamma);
            GraphNode node;node.op_type=OpType::GROUP_RMS_NORM;node.params.i32={group};node.params.f32={1e-6f};
            auto batch=[&](){b.begin_execution();b.begin_graph();for(int j=0;j<100;++j)b.dispatch(node,{&x,&gamma},&out,nullptr);b.end_graph();};
            batch();std::vector<double> samples;
            for(int i=0;i<7;++i){auto start=std::chrono::steady_clock::now();batch();samples.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/100);}
            std::sort(samples.begin(),samples.end());
            std::printf("GROUP_RMS group=%d rows=%d median_us=%.3f\n",group,rows,samples[3]);
            if(b.dispatch_failed())return 1;
        }
        return 0;
    }
    if(argc>1 && std::strcmp(argv[1],"--bench-nvfp4")==0) {
        for(int k:{256,512,2048})for(int m:{1,4,8,16,32,64}) {
            int n=k==256?8192:k==2048?1024:2048,groups=k/16;
            Tensor x=dev(b,Precision::FP32,k,m),w=dev(b,Precision::NVFP4,n,k),o=dev(b,Precision::FP32,n,m);
            Tensor sf=dev(b,Precision::RAW_U8,n*groups+n*4);fill(x);
            std::memset(w.data,0x35,n*k/2);std::memset(sf.data,0x38,n*groups);
            float* globals=reinterpret_cast<float*>(sf.ptr<uint8_t>()+n*groups);
            std::fill(globals,globals+n,.125f);
            w.nvfp4_scales=sf.ptr<uint8_t>();w.nvfp4_row_scales=globals;
            w.nvfp4_q8_pair_data=w.ptr<uint8_t>();w.device.scales_buffer=sf.device.buffer;
            GraphNode node;node.op_type=OpType::MATMUL;
            auto batch=[&](){b.begin_execution();b.begin_graph();for(int j=0;j<100;++j)b.dispatch(node,{&x,&w},&o,nullptr);b.end_graph();};
            if(k==256 && m==1) {
                const auto warm_start=std::chrono::steady_clock::now();
                do {batch();} while(std::chrono::steady_clock::now()-warm_start<std::chrono::milliseconds(500));
            } else batch();
            std::vector<double> samples;
            for(int i=0;i<7;++i){auto start=std::chrono::steady_clock::now();batch();samples.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/100);}
            std::sort(samples.begin(),samples.end());
            std::printf("NVFP4 M=%d N=%d K=%d median_us=%.3f\n",m,n,k,samples[3]);
            if(b.dispatch_failed())return 1;
        }
        return 0;
    }
    {
        auto allocate=b.weight_storage_allocator(WeightStorageLifetime::MODEL);
        auto first=allocate(33*1024*1024),second=allocate(33*1024*1024),tail=allocate(17);
        check(first && second && tail,"resident allocator spans multiple backing buffers");
        check(first.device_buffer!=second.device_buffer && second.device_buffer==tail.device_buffer &&
              tail.device_offset>=second.bytes && tail.device_offset%256==0,
              "arena rollover keeps distinct aligned nonoverlapping views");
        std::memset(first.data,0x31,17);std::memset(second.data,0x52,17);std::memset(tail.data,0x73,17);
        check(static_cast<uint8_t*>(first.data)[0]==0x31 && static_cast<uint8_t*>(second.data)[0]==0x52,
              "writes after rollover preserve earlier allocations");
        std::weak_ptr<void> a=first.owner,c=second.owner;
        first={};second={};
        check(a.expired() && !c.expired(),"backing lifetime follows its remaining allocation views");
        tail={};check(c.expired(),"allocator closure does not retain an empty arena");
        auto restarted=allocate(17);
        check(restarted && restarted.device_offset==0,"arena allocator restarts after all views are released");
        auto independent=b.weight_storage_allocator(WeightStorageLifetime::INDEPENDENT);
        auto x=independent(17),y=independent(17);std::weak_ptr<void> old=x.owner;
        check(x && y && x.device_buffer!=y.device_buffer,"evictable weights retain independent allocations");
        x={};check(old.expired() && y,"evicting one allocation preserves other allocations");
    }
    {
        b.enable_weight_copy_mode();
        constexpr int k=32,n=4;
        std::vector<int8_t> codes(n*k,3);std::vector<float> scales(n,.125f);
        Tensor w=Tensor::create(Precision::INT8,MemoryType::EXTERNAL,n,k,1,1,codes.data());
        w.scales=scales.data();w.group_size=k;w.groups_per_row=1;w.num_groups=n;
        b.wrap_weight(w);
        check(w.device.buffer && w.device.scales_buffer && w.data!=codes.data() && w.scales!=scales.data(),
              "INT8 weight and scales have backend-owned host-visible storage");
        // Mutate the host views after preparation; the GPU must observe these
        // writes directly, with no upload or CPU-side mirror update.
        w.ptr<int8_t>()[0]=7;const_cast<float*>(w.scales)[0]=.25f;
        Tensor x=dev(b,Precision::FP32,k),out=dev(b,Precision::FP32,n);fill(x);
        std::vector<float> ref(n);
        for(int row=0;row<n;++row)for(int j=0;j<k;++j)
            ref[row]+=x.ptr<float>()[j]*w.ptr<int8_t>()[row*k+j]*w.scales[row];
        run(b,OpType::MATMUL,{&x,&w},out);
        check(close(out,ref,2e-3f),"CPU writes to native weight storage are visible to Metal");
    }
    for(int m:{1,3,9,33})for(int k:{17,128}) {
        const int n=k==17?7:36;
        Tensor xa=dev(b,Precision::FP32,k+3,m),wa=dev(b,Precision::RAW_U8,n*k*4+128);
        Tensor ca=dev(b,Precision::FP32,n+4,m);
        Tensor x=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,k,m),w=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,n,k);
        Tensor out=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,n,m);
        x.device=xa.device;x.device.offset=4;x.data=xa.ptr<float>()+1;x.stride[1]=(k+3)*4;
        w.device=wa.device;w.device.offset=128;w.data=wa.ptr<uint8_t>()+128;
        out.device=ca.device;out.device.offset=8;out.data=ca.ptr<float>()+2;out.stride[1]=(n+4)*4;
        std::fill(ca.ptr<float>(),ca.ptr<float>()+ca.nelements(),12345.0f);
        for(int row=0;row<m;++row)for(int j=0;j<k;++j)
            x.ptr<float>()[row*(k+3)+j]=std::sin(float(row*k+j)*.17f)*101317.0f;
        for(int j=0;j<n*k;++j)w.ptr<float>()[j]=std::sin(float(j)*.1237f)*.01317f;
        std::vector<float> ref(n*m),actual(n*m);std::vector<double> magnitude(n*m);
        for(int row=0;row<m;++row)for(int col=0;col<n;++col) {
            double sum=0;
            for(int j=0;j<k;++j){double term=double(x.ptr<float>()[row*(k+3)+j])*w.ptr<float>()[col*k+j];sum+=term;magnitude[row*n+col]+=std::fabs(term);}
            ref[row*n+col]=sum;
        }
        auto read=[&](){for(int row=0;row<m;++row)std::memcpy(actual.data()+row*n,out.ptr<float>()+row*(n+4),n*4);};
        run(b,OpType::MATMUL,{&x,&w},out);read();auto result=host(actual,n,m);
        check(dot_close(result,ref,magnitude),"FP32 weights use full-precision GEMV/GEMM with offset and pitched views");
        run(b,OpType::MATMUL,{&x,&w},out,{1,2,n-4});read();
        for(int row=0;row<m;++row)for(int col=2;col<n-2;++col){ref[row*n+col]/=1+std::exp(-ref[row*n+col]);magnitude[row*n+col]*=1.1;}
        check(dot_close(result,ref,magnitude),"FP32 weight path preserves partial fused activation semantics");
        bool padding=true;for(int row=0;row<m;++row)for(int col:{0,1,n+2,n+3})padding &= ca.ptr<float>()[row*(n+4)+col]==12345.0f;
        check(padding,"FP32 matrix tails leave output padding untouched");
    }
    for(OpType activation:{OpType::SILU,OpType::SIGMOID,OpType::SIGMOID_EXACT})
    for(int layout:{0,1,2,3,4}) {
        constexpr int width=17,rows=3,heads=2,capacity=1024;
        Tensor aa=dev(b,Precision::FP32,capacity),bb=dev(b,Precision::FP32,capacity),cc=dev(b,Precision::FP32,capacity);
        for(int j=0;j<capacity;++j){aa.ptr<float>()[j]=std::sin(j*.17f)*7.3f;bb.ptr<float>()[j]=float(j%131-65)*.0317f;cc.ptr<float>()[j]=12345.f;}
        aa.ptr<float>()[4]=1.731f;aa.ptr<float>()[5]=-0.f;bb.ptr<float>()[8]=-.317f;
        auto view=[&](Tensor t,int offset,int w,int r,int h){t.shape[0]=w;t.shape[1]=r;t.shape[2]=h;t.compute_strides();t.device.offset=offset*4;t.data=t.ptr<float>()+offset;return t;};
        Tensor x=view(aa,4,layout==1?1:width,layout==1?1:rows,layout==1?1:heads);
        Tensor y=view(bb,8,layout==2?1:width,layout==2||layout==3?1:rows,layout==2?1:heads);
        if(layout==4){x.stride[0]=8;x.stride[1]=(2*width+5)*4;x.stride[2]=rows*x.stride[1];x.stride[3]=heads*x.stride[2];}
        Tensor out=view(cc,12,width,rows,heads),product=dev(b,Precision::FP32,width,rows*heads);
        product.shape[1]=rows;product.shape[2]=heads;product.compute_strides();
        run(b,OpType::MUL,{&x,&y},product);run(b,activation,{&product},out);
        std::vector<float> expected(cc.ptr<float>(),cc.ptr<float>()+capacity);
        std::fill_n(cc.ptr<float>(),capacity,12345.f);
        GraphNode mul,act;mul.op_type=OpType::MUL;act.op_type=activation;
        b.begin_execution();b.begin_graph();bool accepted=b.dispatch_mul_activation(mul,act,{&x,&y},&out,nullptr);b.end_graph();
        check(accepted&&!b.dispatch_failed(),"native MUL activation fusion accepted");
        check(std::memcmp(cc.data,expected.data(),capacity*4)==0,"MUL activation preserves strided/broadcast/output canary bits");
        Tensor activation_value=dev(b,Precision::FP32,width,rows*heads);
        activation_value.shape[1]=rows;activation_value.shape[2]=heads;activation_value.compute_strides();
        run(b,activation,{&product},activation_value);
        Tensor scale_back=dev(b,Precision::FP32,4),scale=scale_back;
        scale.shape[0]=1;scale.device.offset=4;scale.data=scale_back.ptr<float>()+1;
        for(float factor:{.25f,2.f,1.5f,-1.f}) {
            scale.ptr<float>()[0]=factor;std::fill_n(cc.ptr<float>(),capacity,12345.f);
            run(b,OpType::MUL,{&activation_value,&scale},out);
            std::vector<float> scaled_expected(cc.ptr<float>(),cc.ptr<float>()+capacity);
            std::fill_n(cc.ptr<float>(),capacity,12345.f);
            b.begin_execution();b.begin_graph();
            bool scaled=b.dispatch_mul_activation_scale(mul,act,{&x,&y},scale,&out,nullptr);
            b.end_graph();check(scaled&&!b.dispatch_failed(),"native scaled MUL activation accepted");
            check(std::memcmp(cc.data,scaled_expected.data(),capacity*4)==0,"scaled activation preserves final rounding and offset canaries");
        }
        if(activation==OpType::SILU&&layout==0) {
            std::fill_n(cc.ptr<float>(),capacity,12345.f);
            Tensor incompatible=x;incompatible.shape[0]=width+1;
            Tensor alias=out;alias.device.buffer=x.device.buffer;
            b.begin_execution();b.begin_graph();
            check(!b.dispatch_mul_activation(mul,act,{&incompatible,&y},&out,nullptr),"incompatible broadcast rejects fusion");
            check(!b.dispatch_mul_activation(mul,act,{&x,&y},&alias,nullptr),"input/output alias rejects fusion");
            check(!b.dispatch_mul_activation_scale(mul,act,{&x,&y},scale_back,&out,nullptr),"non-scalar post factor rejects fusion");
            check(!b.dispatch_mul_activation_scale(mul,act,{&x,&y},scale,&alias,nullptr),"scaled activation alias rejects fusion");
            b.end_graph();check(std::all_of(cc.ptr<float>(),cc.ptr<float>()+capacity,[](float v){return v==12345.f;}),"rejected pointwise fusion leaves output untouched");
        }
    }
    // Two canonical W4 projections share activations, preserving both output bits.
    for(int k:{1024,2048,8192})for(int wide:{128,255,512})for(int narrow:{1,4})
    for(int group_index:{0,1,2})for(bool reverse:{false,true}) {
        const int groups[]={32,64,128};const int widths[]={reverse?narrow:wide,reverse?wide:narrow};
        Tensor xa=dev(b,Precision::FP32,k+8),x=xa;
        for(int j=0;j<k+8;++j)xa.ptr<float>()[j]=std::sin(j*.17f)*.7f;
        x.shape[0]=k;x.device.offset=4*sizeof(float);x.data=xa.ptr<float>()+4;
        Tensor blobs[2],w[2],backs[2],out[2];std::vector<float> expected[2];
        GraphNode nodes[2];
        for(int j=0;j<2;++j) {
            const int n=widths[j],gs=groups[(group_index+j)%3],gpr=k/gs;
            const size_t codes=size_t(n)*k/2,bytes=codes+size_t(n)*gpr*4;
            blobs[j]=dev(b,Precision::RAW_U8,bytes);w[j]=blobs[j];
            w[j].prec=Precision::INT4;w[j].shape[0]=n;w[j].shape[1]=k;w[j].compute_strides();
            w[j].group_size=gs;w[j].groups_per_row=gpr;w[j].num_groups=n*gpr;
            w[j].scales=reinterpret_cast<float*>(blobs[j].ptr<uint8_t>()+codes);
            for(size_t q=0;q<codes;++q)blobs[j].ptr<uint8_t>()[q]=uint8_t(q*37+j*13+11);
            for(int g=0;g<n*gpr;++g)const_cast<float*>(w[j].scales)[g]=float(g%13+1)*.00317f;
            backs[j]=dev(b,Precision::FP32,n+8);out[j]=backs[j];
            out[j].shape[0]=n;out[j].device.offset=4*sizeof(float);out[j].data=backs[j].ptr<float>()+4;
            std::fill_n(backs[j].ptr<float>(),n+8,12345.f);
            nodes[j].op_type=OpType::MATMUL;nodes[j].params.i32={j,1,n-1};
            run(b,OpType::MATMUL,{&x,&w[j]},out[j],nodes[j].params.i32);
            expected[j].assign(backs[j].ptr<float>(),backs[j].ptr<float>()+n+8);
            std::fill_n(backs[j].ptr<float>(),n+8,12345.f);
        }
        b.begin_execution();b.begin_graph();
        bool paired=b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},&out[0],&out[1],nullptr);
        b.end_graph();check(paired&&!b.dispatch_failed(),"native W4 projection pair accepted");
        for(int j=0;j<2;++j)check(std::memcmp(backs[j].data,expected[j].data(),expected[j].size()*4)==0,
            "W4 pair mixed groups, offsets, tails and activations preserve output/padding bits");
        for(bool nonbinary:{false,true}) {
            MatmulPointwiseEpilogue epilogues[]={
                {OpType::SILU,nonbinary?.3f:.25f,nonbinary?1.7f:1.f},
                {reverse?OpType::SIGMOID_EXACT:OpType::SIGMOID,nonbinary?-.75f:.25f,nonbinary?2.5f:2.f}};
            Tensor factors[2];
            for(int j=0;j<2;++j) {
                nodes[j].params.i32={0,0,-1};
                std::fill_n(backs[j].ptr<float>(),widths[j]+8,12345.f);
                Tensor raw=dev(b,Precision::FP32,widths[j]);
                factors[j]=dev(b,Precision::FP32,1);
                factors[j].ptr<float>()[0]=epilogues[j].input_scale;
                run(b,OpType::MATMUL,{&x,&w[j]},raw,nodes[j].params.i32);
                GraphNode mul,act;mul.op_type=OpType::MUL;act.op_type=epilogues[j].activation;
                Tensor scale=dev(b,Precision::FP32,1);scale.ptr<float>()[0]=epilogues[j].output_scale;
                b.begin_execution();b.begin_graph();
                check(b.dispatch_mul_activation_scale(mul,act,{&raw,&factors[j]},scale,&out[j],nullptr),
                    "paired epilogue reference accepted");
                b.end_graph();
                expected[j].assign(backs[j].ptr<float>(),backs[j].ptr<float>()+widths[j]+8);
                std::fill_n(backs[j].ptr<float>(),widths[j]+8,12345.f);
            }
            b.begin_execution();b.begin_graph();
            bool fused=b.dispatch_matmul_pair_epilogue(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},
                epilogues[0],epilogues[1],&out[0],&out[1],nullptr);
            b.end_graph();check(fused&&!b.dispatch_failed(),"native paired projection epilogues accepted");
            for(int j=0;j<2;++j)check(std::memcmp(backs[j].data,expected[j].data(),expected[j].size()*4)==0,
                "paired scaled activations preserve GPU reference and canary bits");
        }
        if(k==1024&&wide==128&&narrow==1&&group_index==0&&!reverse) {
            for(int j=0;j<2;++j)std::fill_n(backs[j].ptr<float>(),widths[j]+8,12345.f);
            Tensor bad_weight=w[1];bad_weight.device.offset=4;
            Tensor other_input=x;
            b.begin_execution();b.begin_graph();
            check(!b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&bad_weight},&out[0],&out[1],nullptr),"offset weight layout falls back");
            check(!b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&other_input,&w[1]},&out[0],&out[1],nullptr),"distinct logical inputs fall back");
            check(!b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},&out[0],&out[0],nullptr),"overlapping outputs fall back");
            MatmulPointwiseEpilogue ea{OpType::SILU,.25f,1.f},eb{OpType::SIGMOID,.25f,2.f};
            check(!b.dispatch_matmul_pair_epilogue(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},ea,eb,&out[0],&out[0],nullptr),"epilogue overlapping outputs fall back");
            ea.activation=OpType::GELU;
            check(!b.dispatch_matmul_pair_epilogue(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},ea,eb,&out[0],&out[1],nullptr),"unsupported epilogue activation falls back");
            ea.activation=OpType::SILU;ea.input_scale=std::numeric_limits<float>::infinity();
            check(!b.dispatch_matmul_pair_epilogue(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},ea,eb,&out[0],&out[1],nullptr),"nonfinite epilogue scale falls back");
            ea.input_scale=.25f;nodes[0].params.i32={1,0,-1};
            check(!b.dispatch_matmul_pair_epilogue(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},ea,eb,&out[0],&out[1],nullptr),"existing projection activation falls back");
            b.end_graph();
            for(int j=0;j<2;++j)check(std::all_of(backs[j].ptr<float>(),backs[j].ptr<float>()+widths[j]+8,
                [](float value){return value==12345.f;}),"pair rejection leaves outputs untouched");
        }
    }
    // Prefill pairs use the same N8 cooperative tiles as separate MATMULs.
    if(b.has_tensor_path())for(int rows:{5,32,64,65,128,129,256,257,512})for(int k:{1024,8192})for(int gs:{32,64,128})for(bool reverse:{false,true}) {
        Tensor xback=dev(b,Precision::FP32,k*rows+8),x=xback;
        fill(xback);x.shape[0]=k;x.shape[1]=rows;x.compute_strides();
        x.device.offset=16;x.data=xback.ptr<float>()+4;
        const int widths[]={reverse?4:255,reverse?255:4};
        Tensor blobs[2],w[2],backs[2],out[2];std::vector<float> expected[2];GraphNode nodes[2];
        for(int j=0;j<2;++j) {
            const int n=widths[j],gpr=k/gs;const size_t codes=size_t(n)*k/2;
            blobs[j]=dev(b,Precision::RAW_U8,codes+size_t(n)*gpr*4);w[j]=blobs[j];
            w[j].prec=Precision::INT4;w[j].shape[0]=n;w[j].shape[1]=k;w[j].compute_strides();
            w[j].group_size=gs;w[j].groups_per_row=gpr;w[j].num_groups=n*gpr;
            w[j].scales=reinterpret_cast<float*>(blobs[j].ptr<uint8_t>()+codes);
            for(size_t q=0;q<codes;++q)blobs[j].ptr<uint8_t>()[q]=q*37+j*13+11;
            for(int g=0;g<n*gpr;++g)const_cast<float*>(w[j].scales)[g]=float(g%7+1)*.00317f;
            backs[j]=dev(b,Precision::FP32,n*rows+8);out[j]=backs[j];
            out[j].shape[0]=n;out[j].shape[1]=rows;out[j].compute_strides();
            out[j].device.offset=16;out[j].data=backs[j].ptr<float>()+4;
            std::fill_n(backs[j].ptr<float>(),n*rows+8,12345.f);
            nodes[j].op_type=OpType::MATMUL;
            run(b,OpType::MATMUL,{&x,&w[j]},out[j]);
            expected[j].assign(backs[j].ptr<float>(),backs[j].ptr<float>()+n*rows+8);
            std::fill_n(backs[j].ptr<float>(),n*rows+8,12345.f);
        }
        b.begin_execution();b.begin_graph();
        bool paired=b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},&out[0],&out[1],nullptr);
        b.end_graph();check(paired&&!b.dispatch_failed(),"native prefill projection pair accepted");
        for(int j=0;j<2;++j)check(std::memcmp(backs[j].data,expected[j].data(),expected[j].size()*4)==0,
            "prefill paired tiles preserve output and offset canary bits");
        if(rows==5&&k==1024&&gs==32&&!reverse) {
            for(int j=0;j<2;++j)std::fill_n(backs[j].ptr<float>(),widths[j]*rows+8,12345.f);
            nodes[0].params.i32={1,0,-1};
            Tensor mismatch=w[1];mismatch.group_size=64;mismatch.groups_per_row=k/64;
            b.begin_execution();b.begin_graph();
            check(!b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},&out[0],&out[1],nullptr),"prefill activated projection falls back");
            nodes[0].params.i32={0,0,-1};
            check(!b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&mismatch},&out[0],&out[1],nullptr),"prefill mixed scale grouping falls back");
            check(!b.dispatch_matmul_pair(nodes[0],nodes[1],{&x,&w[0]},{&x,&w[1]},&out[0],&out[0],nullptr),"prefill aliased outputs fall back");
            b.end_graph();
            for(int j=0;j<2;++j)check(std::all_of(backs[j].ptr<float>(),backs[j].ptr<float>()+widths[j]*rows+8,
                [](float v){return v==12345.f;}),"prefill pair rejection leaves outputs untouched");
        }
    }
    for(bool resident:{false,true})for(int m:{1,3,32,33})for(bool shared:{false,true})for(bool packed:{false,true})for(int h:{32,128,1024}) {
        if(m>3 && h>=1024)continue; // Boundary routing cases need only small projection widths.
        // Real storage/provider path: transfer destinations are Metal contents,
        // and both host reference and GPU consume those same allocations.
        // K48 also exercises the maximum fused-reduction selection count.
        const int e=h==128?17:11,top=h==128?16:10;
        const int i=h>=1024?512:h==128?48:32;
        const float limit=h>=1024 && packed?.25f:0.0f;
        // The legacy CPU softmax router ignores non-unit route scaling.
        // Compare that reference at unit scale; test other scales against the
        // unfused GPU path below, without changing CPU routing semantics here.
        const float route_scale=1.0f;
        auto transport=std::make_shared<MemoryWeights>();
        MoeExpertTensorSpec gs;gs.weight_ref="gate";gs.layer=0;gs.num_experts=e;
        gs.rows=2*i;gs.cols=h;gs.precision=Precision::NVFP4;gs.group_size=16;gs.groups_per_row=h/16;
        gs.flags=packed?MappedFile::FLAG_NVFP4_Q8_PAIR:0;
        gs.data_bytes=gs.rows*h/2;gs.scales_bytes=gs.rows*(h/16)+gs.rows*4;
        gs.scales_offset=e*gs.data_bytes;
        MoeExpertTensorSpec ds=gs;ds.weight_ref="down";ds.rows=h;ds.cols=i;
        ds.groups_per_row=i/16;
        ds.data_bytes=h*i/2;ds.scales_bytes=h*(i/16)+h*4;
        ds.data_offset=gs.scales_offset+e*gs.scales_bytes;
        ds.scales_offset=ds.data_offset+e*ds.data_bytes;
        transport->bytes.resize(ds.scales_offset+e*ds.scales_bytes);
        for(auto spec:{gs,ds})for(int expert=0;expert<e;++expert) {
            auto codes=transport->bytes.data()+spec.data_file_offset(expert);
            for(size_t j=0;j<spec.data_bytes;++j)codes[j]=(j*13+expert*3+17)&255;
            if(packed) {
                std::vector<uint8_t> raw(codes,codes+spec.data_bytes);
                check(pack_nvfp4_q8_pairs(raw.data(),codes,spec.rows,spec.cols),"resident table pair layout");
            }
            auto ptr=transport->bytes.data()+spec.scales_file_offset(expert);
            const size_t block_scales=spec.rows*spec.groups_per_row;
            std::memset(ptr,0x30,block_scales);
            if(resident && m==1 && h>=1024 && !shared && spec.weight_ref=="gate" && expert==e-1)
                ptr[block_scales-1]=0x81; // A late invalid block must reject the gate's normal-scale path.
            const bool reduction_scale_case=m==1 && h>=128 && spec.weight_ref=="down";
            if(reduction_scale_case) {
                // Both packed layouts exercise the validated positive-normal
                // path and the FP16 cache fallback against raw GPU arithmetic.
                constexpr uint8_t values[]={0x00,0x01,0x07,0x08,0x10,0x30,0x38,0x80,0x81,0x87,0x88,0xb0,0xb8};
                for(size_t j=0;j<block_scales;++j)
                    ptr[j]=shared?uint8_t(8+(j+expert)%119):values[(j+expert)%sizeof(values)];
            }
            for(int row=0;row<spec.rows;++row){
                float scale=.015625f*(expert+1);
                if(reduction_scale_case && shared)scale*=1.0f/512; // Keep the represented weight range comparable across scale distributions.
                std::memcpy(ptr+block_scales+row*4,&scale,4);
            }
        }
        MoeExpertCache cache;
        check(cache.open(transport,transport->size(),2),"native weight transport opens");
        std::vector<std::weak_ptr<void>> allocations;
        auto allocate=b.weight_storage_allocator(resident?WeightStorageLifetime::MODEL:WeightStorageLifetime::INDEPENDENT);
        check(cache.set_weight_storage_allocator([&](size_t n){auto s=allocate(n);allocations.push_back(s.owner);return s;}),
              "backend-owned weight allocator configured");
        check(cache.add_source(gs) && cache.add_source(ds),"native provider sources registered");
        auto gate_source=cache.find_source("gate"),down_source=cache.find_source("down");
        if(resident)check(cache.load_resident({{gate_source,down_source}}),"all expert payloads loaded into native buffers");
        auto runner=std::make_unique<MetalBackend>();
        Tensor x=dev(b,Precision::FP32,h,m),router=dev(b,Precision::FP16,e,h),out=dev(b,Precision::FP32,h,m);fill(x);
        for(int j=0;j<e*h;++j)router.ptr<__fp16>()[j]=__fp16(float(j%7)/32);
        Tensor gate=Tensor::create(Precision::NVFP4,MemoryType::EXTERNAL,e*2*i,h);
        Tensor down=Tensor::create(Precision::NVFP4,MemoryType::EXTERNAL,e*h,i);
        gate.expert_source=gate_source;down.expert_source=down_source;
        std::vector<float> reference(h*m);Tensor ref=host(reference,h,m);
        std::vector<const Tensor*> inputs{&x,&router,&gate,&down};
        Tensor sg=dev(b,Precision::FP16,i,h),su=dev(b,Precision::FP16,i,h);
        Tensor sd=dev(b,Precision::FP16,h,i),scale_gate=dev(b,Precision::FP16,1,h);
        if(shared) {
            for(Tensor* w:{&sg,&su,&sd,&scale_gate})for(size_t j=0;j<w->nelements();++j)
                w->ptr<__fp16>()[j]=__fp16(float(int(j%11)-5)/32);
            inputs.insert(inputs.end(),{&sg,&su,&sd,&scale_gate});
        }
        check(kernel_qwen3_moe(inputs,ref,nullptr,h,e,top,i,i,0,true,shared,1,1,route_scale,true,-1,-1,-1,limit,-1),"native allocation host reference");
        ExpertLease lease;
        check(cache.borrow(gate_source,down_source,0,lease,true) && lease.gate_up.device.buffer &&
              lease.gate_up.device.scales_buffer && lease.down.device.buffer,"leases expose native weight buffers");
        check(lease.gate_up.device.buffer==lease.gate_up.device.scales_buffer &&
              lease.gate_up.device.buffer==lease.down.device.buffer &&
              lease.gate_up.device.buffer==lease.down.device.scales_buffer &&
              lease.gate_up.device.offset<lease.gate_up.device.scales_offset &&
              lease.gate_up.device.scales_offset<lease.down.device.offset &&
              lease.down.device.offset<lease.down.device.scales_offset,
              "native expert pair shares one buffer with distinct component offsets");
        lease.finish_use();
        if(resident) {
            ExpertLease view;
            check(cache.borrow(gate_source,down_source,0,view,true) &&
                  view.gate_up.device.buffer==view.gate_up.device.scales_buffer &&
                  view.gate_up.device.scales_offset>view.gate_up.device.offset,
                  "resident views share native backing with distinct offsets");
            view.finish_use();
        }
        runner->set_operator_fallback_policy(OperatorFallbackPolicy::REQUIRE_NATIVE);
        run(*runner,OpType::MOE,inputs,out,{h,e,top,i,i,0,1,int(shared),1,1,1,-1,-1,-1},{route_scale,limit,-1});
        check(close(out,reference,2e-3f),"native storage MoE parity across expert waves");
        if(!resident && m==1) {
            // Reuse transient descriptors across graphs with different route IDs.
            // Previously referenced experts must not leak into the new table.
            std::vector<float> initial(out.ptr<float>(),out.ptr<float>()+h);
            std::vector<__fp16> original(router.ptr<__fp16>(),router.ptr<__fp16>()+e*h);
            for(int shift:{1,2}) {
                for(int expert=0;expert<e;++expert)
                    std::copy_n(original.data()+((expert+shift)%e)*h,h,router.ptr<__fp16>()+expert*h);
                check(kernel_qwen3_moe(inputs,ref,nullptr,h,e,top,i,i,0,true,shared,1,1,route_scale,true,-1,-1,-1,limit,-1),
                    "changed-route native provider host reference");
                run(*runner,OpType::MOE,inputs,out,{h,e,top,i,i,0,1,int(shared),1,1,1,-1,-1,-1},{route_scale,limit,-1});
                check(close(out,reference,2e-3f),"reused demand descriptors follow changed expert IDs");
            }
            std::copy(original.begin(),original.end(),router.ptr<__fp16>());
            run(*runner,OpType::MOE,inputs,out,{h,e,top,i,i,0,1,int(shared),1,1,1,-1,-1,-1},{route_scale,limit,-1});
            check(std::memcmp(out.data,initial.data(),h*4)==0,"reused demand descriptors preserve original output bits");
        }
        if(!resident && m==1 && h==128 && !shared && !packed) {
            std::vector<float> expected(out.ptr<float>(),out.ptr<float>()+h);
            std::vector<int> all(e);for(int id=0;id<e;++id)all[id]=id;
            Graph plan;plan.nodes.resize(inputs.size()+1);plan.runtime.tensors.resize(plan.nodes.size());
            for(size_t n=0;n<inputs.size();++n)plan.runtime.tensors[n]=*inputs[n];
            auto& node=plan.nodes.back();node.op_type=OpType::MOE;
            for(size_t n=0;n<inputs.size();++n)node.inputs.push_back(n);
            node.params.i32={h,e,top,i,i,0,1,0,1,1,1,-1,-1,-1};node.params.f32={route_scale,limit,-1};
            auto warm=[&] {
                for(int id:all){ExpertLease l;check(cache.borrow_native(gate_source,down_source,id,l,true),"warm ready descriptor member");l.finish_use();}
                for(int pass=0;pass<2;++pass){cache.begin_forward_pass();check(cache.request_many(gate_source,down_source,all),"establish hot ready descriptor history");}
            };
            auto trial=[&] {
                auto tx=runner->prepare_expert_transaction(plan);
                check(bool(tx),"native backend admits warmed descriptor transaction");if(!tx)return;
                cache.begin_forward_pass();check(tx->start(),"ready descriptor snapshot starts");
                runner->begin_execution();runner->begin_graph();runner->dispatch(node,inputs,&out,nullptr);runner->end_graph();
                check(!runner->dispatch_failed(),"ready descriptor dispatch");
                check(tx->commit(),"ready descriptor transaction commits actual GPU routes");
                check(std::memcmp(out.data,expected.data(),h*4)==0,"ready descriptor reuse preserves ordinary GPU output bits");
            };
            warm();trial();trial();
            check(cache.clear_resident(),"cached descriptors do not pin ready expert allocations");
            check(std::all_of(allocations.begin(),allocations.end(),[](const auto& p){return p.expired();}),
                  "cached descriptors release all native allocation owners");
            warm();trial(); // Same source IDs with new native allocations must rebuild tables.
        }
        if(m==1 && h>=128) {
            // Test varied per-row/global scales against the exact unfused GPU
            // path. The CPU quantized reference is not a bitwise FP32 oracle
            // near BF16 rounding boundaries. The previous graph is complete,
            // so these coherent host edits cannot race a GPU consumer.
            for(int expert=0;expert<e;++expert) {
                ExpertLease edit;check(cache.borrow(gate_source,down_source,expert,edit,true),"borrow native scales for coherence test");
                for(Tensor* w:{&edit.gate_up,&edit.down})for(int row=0;row<w->shape[0];++row)
                    const_cast<float*>(w->nvfp4_row_scales)[row]=.013173f*(expert+1)*(1+.017f*row);
                edit.finish_use();
            }
            const float comparison_scale=packed?.75f:1.25f;
            for(bool normalize:{false,true}) {
            Tensor fused_alternate=dev(b,Precision::FP32,h,m);
            run(*runner,OpType::MOE,inputs,fused_alternate,{h,e,top,i,i,0,int(normalize),int(shared),1,1,1,-1,-1,-1},{comparison_scale,limit,-1});
            const char* previous=std::getenv("MOLLM_METAL_NVFP4_UNFUSED_REDUCE");
            const bool had_previous=previous!=nullptr;std::string saved=previous?previous:"";
            setenv("MOLLM_METAL_NVFP4_UNFUSED_REDUCE","1",1);
            {
                MetalBackend unfused;
                unfused.set_operator_fallback_policy(OperatorFallbackPolicy::REQUIRE_NATIVE);
                Tensor alternate=dev(b,Precision::FP32,h,m);
                run(unfused,OpType::MOE,inputs,alternate,{h,e,top,i,i,0,int(normalize),int(shared),1,1,1,-1,-1,-1},{comparison_scale,limit,-1});
                check(std::memcmp(fused_alternate.data,alternate.data,h*m*4)==0,"fused down/reduce matches unfused GPU output bits");
            }
            if(had_previous)setenv("MOLLM_METAL_NVFP4_UNFUSED_REDUCE",saved.c_str(),1);
            else unsetenv("MOLLM_METAL_NVFP4_UNFUSED_REDUCE");
            }
        }
        if(resident && m<=32)
            check(!cache.clear_resident(),"device routing table pins resident allocations until backend teardown");
        check(!cache.set_weight_storage_allocator(allocate),"live weight allocations reject allocator replacement");
        if(!resident && m==1)
            check(cache.clear_resident(),"demand expert batch releases leases before backend teardown");
        runner.reset(); // Backend releases persistent resident-table leases first.
        check(cache.clear_resident(),"GPU completion releases every native expert lease");
        check(std::all_of(allocations.begin(),allocations.end(),[](const auto& p){return p.expired();}),
              "native allocations released with provider storage");
    }
    for(int hidden:{1,47,256,2048})for(int streams:{1,3,4,7,16})for(int k:{32,64,96,128,256,512,1024}) {
        int width=hidden*streams,groups=k/32,qbytes=width*k/2;
        Tensor storage=dev(b,Precision::RAW_U8,qbytes+width*groups*4);
        auto* packed=storage.ptr<uint8_t>();auto* scales=reinterpret_cast<float*>(packed+qbytes);
        for(int j=0;j<qbytes;++j)packed[j]=uint8_t((j*37+11)%256);
        for(int j=0;j<width*groups;++j)scales[j]=float(j%7+1)/4096;
        Tensor weight=Tensor::create(Precision::INT4,MemoryType::EXTERNAL,width,k,1,1,packed);
        weight.device=storage.device;weight.scales=scales;weight.group_size=32;weight.groups_per_row=groups;weight.num_groups=width*groups;
        Tensor x=dev(b,Precision::FP32,width),low=dev(b,Precision::FP32,k),logits=dev(b,Precision::FP32,width);
        Tensor out=dev(b,Precision::FP32,hidden),ref=dev(b,Precision::FP32,hidden);fill(x);fill(low);
        run(b,OpType::MATMUL,{&low,&weight},logits);
        GraphNode up,reduce;up.op_type=OpType::MATMUL;reduce.op_type=OpType::GR_REDUCE;reduce.params.i32={hidden,streams};
        b.begin_graph();check(b.dispatch_sigmoid_gr_reduce(reduce,{&x,&logits},&ref,nullptr),"W4 project/reduce GPU reference dispatch");b.end_graph();
        b.begin_graph();check(b.dispatch_hc_up_reduce(up,reduce,{&x,&low,&weight},&out,nullptr),"W4 project/reduce accepts generic decode shapes");b.end_graph();
        check(!b.dispatch_failed() && std::memcmp(out.data,ref.data,hidden*4)==0,"W4 project/sigmoid/reduce preserves GPU output bits");
        float saved=out.ptr<float>()[0];Tensor invalid=weight;invalid.group_size=64;
        b.begin_graph();check(!b.dispatch_hc_up_reduce(up,reduce,{&x,&low,&invalid},&out,nullptr),"W4 project/reduce rejects unsupported format");b.end_graph();
        b.begin_graph();check(!b.dispatch_hc_up_reduce(up,reduce,{&x,&low,&weight},&x,nullptr),"W4 project/reduce rejects output overlap");b.end_graph();
        check(out.ptr<float>()[0]==saved,"rejected W4 project/reduce leaves output untouched");
    }
    for(int hidden:{47,256,2048})for(int rows:{1,3})for(int streams:{1,3,4})for(int norm_groups:{1,2,4}) {
        const int width=hidden*streams,group=hidden*norm_groups;
        if(width%group)continue;
        auto view=[&](int cols,int offset,bool sentinel=false) {
            Tensor t=dev(b,Precision::FP32,cols+8,rows+1);
            for(size_t i=0;i<t.nelements();++i)t.ptr<float>()[i]=sentinel?12345.0f:std::sin(float(i)*.173f)*1.13f;
            t.data=t.ptr<float>()+offset;t.device.offset=offset*4;t.shape[0]=cols;t.shape[1]=rows;return t;
        };
        Tensor branch=view(hidden,1),residual=view(width,3),gates=view(streams,2);
        Tensor gamma=view(width,1);gamma.shape[1]=1;
        Tensor carry=view(width,2,true),out=view(width,4,true),ref_carry=view(width,2,true),ref_out=view(width,4,true);
        run(b,OpType::GR_INJECT,{&branch,&residual,&gates},ref_carry,{hidden,streams});
        run(b,OpType::GROUP_RMS_NORM,{&ref_carry,&gamma},ref_out,{group},{1e-6f});
        GraphNode inject,norm;inject.op_type=OpType::GR_INJECT;inject.params.i32={hidden,streams};
        norm.op_type=OpType::GROUP_RMS_NORM;norm.params.i32={group};norm.params.f32={1e-6f};
        b.begin_execution();b.begin_graph();
        check(b.dispatch_gr_inject_rms(inject,norm,{&branch,&residual,&gates,&gamma},&carry,&out,nullptr),"dual-output inject/RMS accepts pitched offset views");
        b.end_graph();check(!b.dispatch_failed(),"dual-output inject/RMS completes");
        bool same_carry=true,same_norm=true,padding=true;
        for(int row=0;row<rows;++row) {
            same_carry&=std::memcmp(carry.ptr<float>()+row*(width+8),ref_carry.ptr<float>()+row*(width+8),width*4)==0;
            same_norm&=std::memcmp(out.ptr<float>()+row*(width+8),ref_out.ptr<float>()+row*(width+8),width*4)==0;
            for(int d=width;d<width+8;++d)padding&=carry.ptr<float>()[row*(width+8)+d]==12345 && out.ptr<float>()[row*(width+8)+d]==12345;
        }
        if(!same_carry || !same_norm)
            std::fprintf(stderr,"inject/RMS mismatch: hidden=%d rows=%d streams=%d groups=%d carry_equal=%d norm_equal=%d\n",
                         hidden,rows,streams,norm_groups,same_carry,same_norm);
        check(same_carry && same_norm,"dual-output inject/RMS preserves both unfused GPU output bits");
        check(padding,"dual-output inject/RMS leaves output padding untouched");
        const float saved=carry.ptr<float>()[0];
        Tensor invalid=gates;invalid.shape[0]--;
        b.begin_graph();check(!b.dispatch_gr_inject_rms(inject,norm,{&branch,&residual,&invalid,&gamma},&carry,&out,nullptr),"inject/RMS invalid shapes reject without dispatch");b.end_graph();
        b.begin_graph();check(!b.dispatch_gr_inject_rms(inject,norm,{&branch,&residual,&gates,&gamma},&carry,&carry,nullptr),"inject/RMS overlapping outputs reject before writing");b.end_graph();
        check(carry.ptr<float>()[0]==saved,"rejected inject/RMS leaves carry untouched");
    }
    for(int hidden:{7,256,2048})for(int streams:{1,4,7})for(int rows:{1,3}) {
        const int width=hidden*streams,pitch=width+8;
        Tensor x=dev(b,Precision::FP32,pitch,rows+1),logits=dev(b,Precision::FP32,pitch,rows+1);
        Tensor gates=dev(b,Precision::FP32,pitch,rows),out=dev(b,Precision::FP32,hidden+8,rows+1);
        Tensor reference=dev(b,Precision::FP32,hidden+8,rows+1);
        fill(x);for(size_t j=0;j<logits.nelements();++j)logits.ptr<float>()[j]=std::sin(float(j)*.173f)*12;
        x.device.offset+=4;x.data=x.ptr<float>()+1;x.shape[0]=width;x.shape[1]=rows;
        logits.device.offset+=12;logits.data=logits.ptr<float>()+3;logits.shape[1]=rows;
        run(b,OpType::SIGMOID,{&logits},gates);
        logits.shape[0]=width;gates.shape[0]=width;
        out.device.offset+=8;out.data=out.ptr<float>()+2;out.shape[0]=hidden;out.shape[1]=rows;
        reference.device.offset+=8;reference.data=reference.ptr<float>()+2;reference.shape[0]=hidden;reference.shape[1]=rows;
        std::fill(out.ptr<float>(),out.ptr<float>()+rows*(hidden+8),12345);
        run(b,OpType::GR_REDUCE,{&x,&gates},reference,{hidden,streams});
        GraphNode n;n.op_type=OpType::GR_REDUCE;n.params.i32={hidden,streams};
        b.begin_execution();b.begin_graph();
        check(b.dispatch_sigmoid_gr_reduce(n,{&x,&logits},&out,nullptr),"Metal sigmoid/reduce fusion accepts pitched offset views");
        b.end_graph();check(!b.dispatch_failed(),"fused sigmoid/reduce completes");
        bool equal=true,padding=true;
        for(int row=0;row<rows;++row) {
            equal&=std::memcmp(out.ptr<float>()+row*(hidden+8),reference.ptr<float>()+row*(hidden+8),hidden*4)==0;
            for(int d=hidden;d<hidden+8;++d)padding&=out.ptr<float>()[row*(hidden+8)+d]==12345;
        }
        check(equal,"sigmoid/reduce fusion preserves unfused GPU output bits");
        check(padding,"sigmoid/reduce fusion preserves row padding");
        Tensor invalid=logits;invalid.shape[0]-=1;
        const auto previous=out.ptr<float>()[0];
        b.begin_graph();check(!b.dispatch_sigmoid_gr_reduce(n,{&x,&invalid},&out,nullptr),"invalid fused shapes allow original graph fallback");b.end_graph();
        check(out.ptr<float>()[0]==previous,"rejected fusion leaves output untouched");
    }
    for(int group:{47,256,1024,2048,2049,4096})for(int tokens:{1,3}) {
        const int width=group*4;
        Tensor x=dev(b,Precision::FP32,width,tokens),gamma=dev(b,Precision::FP32,width),out=dev(b,Precision::FP32,width,tokens);
        for(size_t j=0;j<x.nelements();++j)x.ptr<float>()[j]=std::sin(float(j)*.173f)*(1+float(j%23));
        for(int j=0;j<width;++j)gamma.ptr<float>()[j]=.5f+float(j%19)/17;
        std::vector<float> reference(x.nelements());Tensor r=host(reference,width,tokens);
        check(kernel_group_rms_norm(x,gamma,r,group,1e-6f),"CPU wide/tail grouped norm reference");
        run(b,OpType::GROUP_RMS_NORM,{&x,&gamma},out,{group},{1e-6f});
        check(close(out,reference,2e-5f),"wide/tail grouped norm multi-SIMD parity");
        if(group>=1024) {
            const char* previous=std::getenv("MOLLM_METAL_GROUP_RMS_SINGLE_SIMD");
            const bool had_previous=previous!=nullptr;const std::string saved=previous?previous:"";
            setenv("MOLLM_METAL_GROUP_RMS_SINGLE_SIMD","1",1);
            {
                MetalBackend single;
                Tensor alternate=dev(single,Precision::FP32,width,tokens);
                run(single,OpType::GROUP_RMS_NORM,{&x,&gamma},alternate,{group},{1e-6f});
                check(std::memcmp(out.data,alternate.data,out.nelements()*sizeof(float))==0,
                      "wide grouped norm preserves single-SIMD output bits");
            }
            if(had_previous)setenv("MOLLM_METAL_GROUP_RMS_SINGLE_SIMD",saved.c_str(),1);
            else unsetenv("MOLLM_METAL_GROUP_RMS_SINGLE_SIMD");
        }
    }
    for(int tokens:{1,3}) {
        const int h=32,s=4,w=h*s;
        Tensor x=dev(b,Precision::FP32,w,tokens),g=dev(b,Precision::FP32,w,tokens);
        Tensor gamma=dev(b,Precision::FP32,w),o=dev(b,Precision::FP32,w,tokens);
        fill(x);fill(g);for(int i=0;i<w;++i)gamma.ptr<float>()[i]=1+float(i%7)/16;
        std::vector<float> ref(w*tokens);Tensor r=host(ref,w,tokens);
        check(kernel_group_rms_norm(x,gamma,r,h,1e-6f),"CPU grouped norm reference");
        run(b,OpType::GROUP_RMS_NORM,{&x,&gamma},o,{h},{1e-6f});
        check(close(o,ref),"Group RMSNorm decode/prefill parity");
        Tensor reduced=dev(b,Precision::FP32,h,tokens);
        std::vector<float> rr(h*tokens);Tensor rt=host(rr,h,tokens);
        check(kernel_gr_reduce(x,g,rt,h,s),"CPU GR reduce reference");
        run(b,OpType::GR_REDUCE,{&x,&g},reduced,{h,s});
        check(close(reduced,rr),"GR reduce BF16 boundary parity");
        Tensor gates=dev(b,Precision::FP32,s,tokens);fill(gates);
        check(kernel_gr_inject(reduced,x,gates,r,h,s),"CPU GR inject reference");
        run(b,OpType::GR_INJECT,{&reduced,&x,&gates},o,{h,s});
        check(close(o,ref),"GR inject BF16 boundary parity");
        Tensor value=dev(b,Precision::FP32,h,tokens);fill(value);
        check(kernel_ple_gate(x,g,value,r,h,s),"CPU PLE gate reference");
        run(b,OpType::PLE_GATE,{&x,&g,&value},o,{h,s});
        check(close(o,ref),"PLE gate decode/prefill parity");
    }
    for(int tokens:{1,5}) {
        const int channels=7,k=3,dilation=2,history=(k-1)*dilation;
        Tensor x=dev(b,Precision::FP32,channels,tokens),w=dev(b,Precision::FP32,channels,k);
        Tensor state=dev(b,Precision::FP32,channels,history),o=dev(b,Precision::FP32,channels,tokens);
        fill(x);fill(w);fill(state);
        std::vector<float> sr(state.ptr<float>(),state.ptr<float>()+state.nelements()),ref(o.nelements());
        Tensor st=host(sr,channels,history),r=host(ref,channels,tokens);
        int real=tokens==1?1:3;
        check(kernel_ple_dilated_conv(x,w,st,r,k,dilation,real),"CPU PLE convolution reference");
        run(b,OpType::PLE_DILATED_CONV,{&x,&w,&state},o,{k,dilation,real});
        check(close(o,ref),"PLE causal convolution with padding");
        check(close(state,sr),"PLE convolution history update");
    }
    for(bool bf16:{false,true})for(int ngram:{2,3,8})for(int hp:{1,8})
    for(int tokens:{1,33})for(bool initialized:{false,true})for(bool padded:{false,true}) {
        const int heads=(ngram-1)*hp,row_dim=2,real=tokens-int(padded);
        std::vector<int32_t> sz(heads),off(heads),hc(ngram);
        int rows=0;for(int h=0;h<heads;++h){sz[h]=5+2*h;off[h]=rows;rows+=sz[h];}
        for(int j=0;j<ngram-1;++j)hc[j]=initialized && j%2==0?99:j*37-111;
        hc.back()=int(initialized);
        Tensor ids=dev(b,Precision::INT32,tokens),hist=dev(b,Precision::INT32,ngram);
        Tensor sizes=dev(b,Precision::INT32,heads),offsets=dev(b,Precision::INT32,heads);
        Tensor scale=dev(b,Precision::FP32,1),table=dev(b,Precision::RAW_U8,row_dim*(bf16?2:1),rows);
        Tensor o=dev(b,Precision::FP32,heads*row_dim,tokens);
        std::memcpy(hist.data,hc.data(),hc.size()*4);
        std::memcpy(sizes.data,sz.data(),heads*4);std::memcpy(offsets.data,off.data(),heads*4);
        scale.ptr<float>()[0]=.25f;
        for(int row=0;row<rows;++row)for(int d=0;d<row_dim;++d) {
            if(bf16){uint16_t value=uint16_t(0x3e80+row*row_dim+d);std::memcpy(table.ptr<uint8_t>()+(row*row_dim+d)*2,&value,2);}
            else table.ptr<uint8_t>()[row*row_dim+d]=uint8_t(8+(d?row/119:row%119));
        }
        const int32_t seed_low=-123456789,seed_high=-1;
        const uint64_t seed=(uint64_t(uint32_t(seed_high))<<32)|uint32_t(seed_low);
        Tensor hs=Tensor::create(Precision::INT32,MemoryType::EXTERNAL,ngram,1,1,1,hc.data());
        std::vector<float> ref(o.nelements());Tensor r=host(ref,heads*row_dim,tokens);
        for(int pass=0;pass<2;++pass) {
            for(int t=0;t<tokens;++t)ids.ptr<int32_t>()[t]=(t+pass)%7==0?99:t*13-100;
            check(kernel_ple_lookup(ids,hs,table,scale,sizes,offsets,r,ngram,hp,99,100,7,seed,real,nullptr,bf16),"CPU PLE lookup reference");
            run(b,OpType::PLE_LOOKUP,{&ids,&hist,&table,&scale,&sizes,&offsets},o,
                {ngram,hp,99,100,7,seed_low,seed_high,real,int(bf16)});
            check(std::memcmp(o.data,ref.data(),o.nbytes())==0,"PLE FP8/BF16 multi-chunk output bits");
            check(std::memcmp(hist.data,hc.data(),hc.size()*4)==0,"PLE EOS/padding/history initialization bits");
        }
    }
    {
        Tensor x=dev(b,Precision::FP32,16),w=dev(b,Precision::NVFP4,256,16),out=dev(b,Precision::FP32,256);
        Tensor sf=dev(b,Precision::RAW_U8,256+256*4);
        std::fill(x.ptr<float>(),x.ptr<float>()+16,1.0f);std::memset(w.data,0x22,w.nbytes());
        for(int j=0;j<256;++j)sf.ptr<uint8_t>()[j]=j;
        float* globals=reinterpret_cast<float*>(sf.ptr<uint8_t>()+256);std::fill(globals,globals+256,1.0f);
        w.nvfp4_scales=sf.ptr<uint8_t>();w.nvfp4_row_scales=globals;w.device.scales_buffer=sf.device.buffer;
        run(b,OpType::MATMUL,{&x,&w},out);
        bool exact=true;
        for(int j=0;j<256;++j) {
            float expected=16*decode_fp8_e4m3fn(j),actual=out.ptr<float>()[j];
            exact &= std::isnan(expected)?std::isnan(actual):expected==actual;
        }
        check(exact,"all 256 E4M3 codes match independent CPU decoding, including NaNs and subnormals");
        std::memset(sf.data,0x38,256);
        for(int row=0;row<256;++row)std::memset(w.ptr<uint8_t>()+row*8,(row&15)*17,8);
        run(b,OpType::MATMUL,{&x,&w},out);
        const float values[8]={0,.5f,1,1.5f,2,3,4,6};exact=true;
        for(int row=0;row<256;++row)
            exact &= out.ptr<float>()[row]==16*values[row&7]*((row&8)?-1.0f:1.0f);
        check(exact,"all 16 E2M1 codes match independent scalar values exactly");
    }
    for(int m:{1,3,5,9,17,33})for(bool packed:{false,true})for(int k:{48,64,144,512,2048}) {
        const int n=(m==1 || m==3)?(packed?132:133):m>=8?
            (m==9 && k==144 && !packed?37:(packed || k%64?36:37)):(packed || k%64?8:7),groups=k/16;
        Tensor x=dev(b,Precision::FP32,k,m),w=dev(b,Precision::NVFP4,n,k),o=dev(b,Precision::FP32,n,m);
        Tensor storage=dev(b,Precision::RAW_U8,n*k/2+128);
        w.device.buffer=storage.device.buffer;w.device.offset=128;
        w.data=storage.ptr<uint8_t>()+128;
        Tensor scales=dev(b,Precision::RAW_U8,n*groups+n*4+64);fill(x);
        Tensor xp,op;
        if(m>=8) {
            xp=dev(b,Precision::FP32,k+4,m);op=dev(b,Precision::FP32,n+4,m);
            x.data=xp.ptr<float>()+4;x.device=xp.device;x.device.offset=16;x.stride[1]=(k+4)*4;
            o.data=op.ptr<float>()+2;o.device=op.device;o.device.offset=8;o.stride[1]=(n+4)*4;
            std::fill(op.ptr<float>(),op.ptr<float>()+op.nelements(),12345.0f);
            for(int t=0;t<m;++t)for(int j=0;j<k;++j)
                x.ptr<float>()[t*(k+4)+j]=std::sin(float(t*k+j)*.17f)*(k==144?101317.0f:1.01317f);
        }
        auto result=[&]() {
            std::vector<float> actual(n*m);
            for(int t=0;t<m;++t)std::memcpy(actual.data()+t*n,o.ptr<float>()+t*(o.stride[1]/4),n*4);
            return actual;
        };
        scales.data=scales.ptr<uint8_t>()+64;
        std::vector<uint8_t> codes(n*k/2);
        for(size_t i=0;i<codes.size();++i)codes[i]=(i*13+17)&255;
        if(packed)check(pack_nvfp4_q8_pairs(codes.data(),w.ptr<uint8_t>(),n,k),"native pair packing");
        else std::memcpy(w.data,codes.data(),codes.size());
        for(int i=0;i<n*groups;++i)scales.ptr<uint8_t>()[i]=0x30+i%8;
        float* globals=reinterpret_cast<float*>(scales.ptr<uint8_t>()+n*groups);
        for(int i=0;i<n;++i){const float value=.125f*(i+1);std::memcpy(reinterpret_cast<uint8_t*>(globals)+i*4,&value,4);}
        w.group_size=16;w.groups_per_row=groups;w.nvfp4_scales=scales.ptr<uint8_t>();w.nvfp4_row_scales=globals;
        w.nvfp4_q8_pair_data=packed?w.ptr<uint8_t>():nullptr;
        w.device.scales_buffer=scales.device.buffer;
        w.device.scales_offset=64;
        const float values[]={0,.5f,1,1.5f,2,3,4,6};std::vector<float> ref(n*m);std::vector<double> magnitude(n*m);
        for(int t=0;t<m;++t)for(int row=0;row<n;++row) {
            float row_global;std::memcpy(&row_global,reinterpret_cast<const uint8_t*>(globals)+row*4,4);
            double sum=0;
            for(int j=0;j<k;++j){int code=(codes[row*k/2+j/2]>>((j&1)*4))&15;
                float term=x.ptr<float>()[t*(x.stride[1]/4)+j]*values[code&7]*(code&8?-1:1)*decode_fp8_e4m3fn(scales.ptr<uint8_t>()[row*groups+j/16]);
                sum+=term;magnitude[t*n+row]+=std::fabs(double(term)*row_global);}
            ref[t*n+row]=sum*row_global;
        }
        run(b,OpType::MATMUL,{&x,&w},o);
        auto actual=result();auto actual_tensor=host(actual,n,m);
        check(m>=8?dot_close(actual_tensor,ref,magnitude):close(actual_tensor,ref),"NVFP4 decode/prefill, row-major/pair-packed parity");
        run(b,OpType::MATMUL,{&x,&w},o,{1,2,n-4});
        for(int t=0;t<m;++t)for(int row=2;row<n-2;++row)ref[t*n+row]/=1+std::exp(-ref[t*n+row]);
        actual=result();actual_tensor=host(actual,n,m);
        for(int t=0;t<m;++t)for(int row=2;row<n-2;++row)magnitude[t*n+row]*=1.1;
        check(m>=8?dot_close(actual_tensor,ref,magnitude):close(actual_tensor,ref),"NVFP4 partial fused activation and buffer-view offsets");
        if(m>=8) {
            bool intact=true;
            for(int t=0;t<m;++t)for(int j:{0,1,n+2,n+3})intact &= op.ptr<float>()[t*(n+4)+j]==12345.0f;
            check(intact,"NVFP4 tiled tails preserve output-view padding");
        }
    }
    for(int m:{1,3})for(bool provider_backed:{false,true})for(bool shared:{false,true})for(int e:{3,11}) {
        constexpr int h=32,i=32;
        const int top=e==3?2:10;
        Tensor x=dev(b,Precision::FP32,h,m),router=dev(b,Precision::FP16,e,h);
        Tensor gate=dev(b,Precision::NVFP4,e*2*i,h),down=dev(b,Precision::NVFP4,e*h,i);
        Tensor gs=dev(b,Precision::RAW_U8,e*2*i*(h/16)+e*2*i*4);
        Tensor ds=dev(b,Precision::RAW_U8,e*h*(i/16)+e*h*4);
        auto setup=[&](Tensor& w,Tensor& sf) {
            for(size_t j=0;j<w.nbytes();++j)w.ptr<uint8_t>()[j]=(j*7+19)&255;
            size_t scales=w.shape[0]*w.shape[1]/16;
            std::fill(sf.ptr<uint8_t>(),sf.ptr<uint8_t>()+scales,0x38);
            auto globals=reinterpret_cast<float*>(sf.ptr<uint8_t>()+scales);
            std::fill(globals,globals+w.shape[0],.125f);
            w.nvfp4_scales=sf.ptr<uint8_t>();w.nvfp4_row_scales=globals;
            w.group_size=16;w.groups_per_row=w.shape[1]/16;
        };
        setup(gate,gs);setup(down,ds);fill(x);
        for(int n=0;n<e;++n)for(int k=0;k<h;++k)router.ptr<__fp16>()[n*h+k]=__fp16(float((k%7)-3)*(n+1)/32);
        Tensor o=dev(b,Precision::FP32,h,m);std::vector<float> ref(h*m);Tensor r=host(ref,h,m);
        std::vector<const Tensor*> ins={&x,&router,&gate,&down};
        Tensor sg=dev(b,Precision::FP16,i,h),su=dev(b,Precision::FP16,i,h);
        Tensor sd=dev(b,Precision::FP16,h,i),scale_gate=dev(b,Precision::FP16,1,h);
        if(shared) {
            for(Tensor* w:{&sg,&su,&sd,&scale_gate})
                for(size_t j=0;j<w->nelements();++j)w->ptr<__fp16>()[j]=__fp16(float(int(j%11)-5)/32);
            ins.insert(ins.end(),{&sg,&su,&sd,&scale_gate});
        }
        check(kernel_qwen3_moe(ins,r,nullptr,h,e,top,i,i,0,true,shared),"CPU NVFP4 MoE reference");
        TestProvider provider(gate,down,h,i,e);
        if(provider_backed){gate.expert_source=&provider.gate_source;down.expert_source=&provider.down_source;}
        b.set_operator_fallback_policy(OperatorFallbackPolicy::REQUIRE_NATIVE);
        run(b,OpType::MOE,ins,o,{h,e,top,i,i,0,1,int(shared),1,1,1,-1,-1,-1},{1,0,-1});
        check(close(o,ref,2e-3f),"NVFP4 MoE resident/provider, decode/prefill parity");
        if(provider_backed)check(provider.borrows>0 && provider.borrows==provider.releases && provider.live==0,
            "generic provider copies survive immediate host-slot recycling");
    }
    {
        Tensor x=dev(b,Precision::FP32,7,3),out=dev(b,Precision::FP32,28,6);fill(x);
        std::vector<float> ref(out.nelements());
        for(int t=0;t<6;++t)for(int d=0;d<28;++d)ref[t*28+d]=x.ptr<float>()[(t%3)*7+d%7];
        run(b,OpType::TILE,{&x},out,{4,2,1,1});
        check(close(out,ref),"TILE supports dim-0 and dim-1 replication");
    }
    {
        Tensor x=dev(b,Precision::FP32,32),r=dev(b,Precision::FP16,3,32);
        Tensor gate=dev(b,Precision::NVFP4,192,32),down=dev(b,Precision::NVFP4,96,32);
        Tensor out=dev(b,Precision::FP32,32);std::fill(out.ptr<float>(),out.ptr<float>()+32,123.0f);
        GraphNode n;n.op_type=OpType::MOE;n.params.i32={32,3,2,32,32,0,1,0,2,1,0,-1,-1,-1};
        b.set_operator_fallback_policy(OperatorFallbackPolicy::REQUIRE_NATIVE);
        b.clear_dispatch_error();b.begin_graph();b.dispatch(n,{&x,&r,&gate,&down},&out,nullptr);b.end_graph();
        check(b.dispatch_failed(),"unsupported native MoE variant reports failure");
        check(std::all_of(out.ptr<float>(),out.ptr<float>()+32,[](float x){return x==123;}),
            "native-only rejection leaves output untouched instead of invoking CPU fallback");
    }
    return failures?1:0;
}
