#pragma once

struct ExecContext;

// Bind read-only model weights and the node whose input starts each prediction.
void prepare_moe_predictions(ExecContext& ctx);
