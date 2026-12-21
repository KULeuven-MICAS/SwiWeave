#include <cstdio>
#include <cstdlib>
#include <memory>

#include "Vtestharness.h"
#include "Vtestharness__Dpi.h"
#include "verilated.h"

// The imported Snitch runtime can query these callbacks even in a batch run.
svBit disable_tracing() { return 1; }
const char* get_trace_file_prefix() { return ""; }

int main(int argc, char** argv) {
    auto context = std::make_unique<VerilatedContext>();
    context->commandArgs(argc, argv);
    auto top = std::make_unique<Vtestharness>(context.get());

    // The testbench advances by half a reference period per timed event
    // after its short reset pulse. Report elapsed simulation time on request.
    const bool progress = context->commandArgsPlusMatch("progress")[0] != 0;
    uint64_t ticks_per_us = 1;
    for (int i = context->timeprecision(); i < -6; ++i) ticks_per_us *= 10;
    uint64_t next_report = ticks_per_us;
    while (!context->gotFinish()) {
        if (progress && context->time() >= next_report) {
            std::fprintf(stderr, "Simulated %llu us\n",
                         static_cast<unsigned long long>(context->time() / ticks_per_us));
            next_report += 100 * ticks_per_us;
        }
        top->eval();
        if (!top->eventsPending()) break;
        // The initial reset pulse is only 10 ps, shorter than a clock tick.
        context->time(top->nextTimeSlot());
    }
    top->final();
    return context->gotFinish() && !context->gotError() ? EXIT_SUCCESS : EXIT_FAILURE;
}
