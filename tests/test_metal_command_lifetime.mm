#include "backends/metal/command_context.h"
#include <memory>
#include <cstdlib>
#include <cstdio>

int main(){@autoreleasepool {
    auto device=MTLCreateSystemDefaultDevice();if(!device)return 77;
    auto queue=[device newCommandQueue];
    int failures=0;
    auto check=[&](bool pass,const char* message){std::printf("%s %s\n",pass?"PASS":"FAIL",message);failures+=!pass;};
    auto retain=[](MetalCommandContext& commands){
        auto owner=std::make_shared<int>(42);std::weak_ptr<int> weak=owner;
        commands.retain_until_completed(owner);return weak;
    };
    bool failed=false;
    {
        MetalCommandContext commands((__bridge void*)queue,nullptr);
        commands.begin_graph();auto first=retain(commands);
        commands.release_completed_owners();
        check(!first.expired(),"unsubmitted GPU work keeps its owner alive");
        commands.synchronize_for_host_read(failed);
        check(first.expired(),"host read completion releases its owner");
        commands.begin_graph();auto prefix=retain(commands);
        [commands.enc endEncoding];commands.enc=nil;
        auto submitted=commands.cmd;[submitted commit];commands.cmd=nil;
        commands.ensure_encoder();auto continuation=retain(commands);
        [submitted waitUntilCompleted];commands.release_completed_owners();
        check(prefix.expired(),"completed asynchronous prefix releases its owner");
        check(!continuation.expired(),"prefix completion cannot release a later command owner");
        commands.end_graph(failed);
        check(continuation.expired(),"graph completion releases continuation owners");
        commands.begin_graph();auto synced=retain(commands);
        const char* old=std::getenv("MOLLM_METAL_SYNC_EACH");
        std::string saved=old?old:"";bool had=old!=nullptr;
        setenv("MOLLM_METAL_SYNC_EACH","1",1);commands.sync_point(failed);
        if(had)setenv("MOLLM_METAL_SYNC_EACH",saved.c_str(),1);else unsetenv("MOLLM_METAL_SYNC_EACH");
        check(synced.expired(),"debug synchronization also completes owners");
        commands.end_graph(failed);
    }
    std::weak_ptr<int> teardown;
    {
        MetalCommandContext commands((__bridge void*)queue,nullptr);
        commands.begin_graph();teardown=retain(commands);
        check(!teardown.expired(),"pending owner survives until context teardown");
    }
    check(teardown.expired(),"context teardown drains pending work before release");
    check(!failed,"all command buffers completed successfully");
    return failures?1:0;
}}
