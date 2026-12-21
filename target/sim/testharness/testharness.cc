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

    while (!context->gotFinish()) {
        top->eval();
        if (!top->eventsPending()) break;
        // The initial reset pulse is only 10 ps, shorter than a clock tick.
        context->time(top->nextTimeSlot());
    }
    top->final();
    return context->gotFinish() && !context->gotError() ? EXIT_SUCCESS : EXIT_FAILURE;
}
