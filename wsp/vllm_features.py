"""Read-only vLLM worker hooks: capture prompt residuals during normal prefill."""
import numpy as np
import torch


class FeatureWorker:
    def install_feature_capture(self):
        runner = self.model_runner
        model = runner.get_model()
        self._wsp_features = {}
        self._wsp_plan = []
        self._wsp_handles = []

        def prepare(module, args, kwargs):
            batch = runner.input_batch
            starts = runner.query_start_loc.np
            lengths = runner.seq_lens.np
            plan = []
            for index, request_id in enumerate(batch.req_ids):
                if request_id not in self._wsp_features and lengths[index] == batch.num_prompt_tokens[index]:
                    if starts[index + 1] - starts[index] <= 1:
                        raise RuntimeError("Feature capture requires an unchunked prompt prefill.")
                    plan.append((request_id, int(starts[index + 1] - 1)))
            self._wsp_plan = plan
            if plan:
                hidden = kwargs.get("hidden_states", args[1] if len(args) > 1 else None)
                selected = hidden[[index for _, index in plan]].detach().float().cpu().numpy()
                for (request_id, _), value in zip(plan, selected):
                    self._wsp_features[request_id] = {0: value.copy()}

        def save_layer(layer_index):
            def hook(module, args, value):
                if not self._wsp_plan:
                    return
                hidden, residual = value
                selected_indices = [index for _, index in self._wsp_plan]
                selected = (hidden[selected_indices] + residual[selected_indices]).detach().float().cpu().numpy()
                for (request_id, _), vector in zip(self._wsp_plan, selected):
                    self._wsp_features[request_id][layer_index] = vector.copy()
            return hook

        layers = model.model.layers
        self._wsp_handles.append(layers[0].register_forward_pre_hook(prepare, with_kwargs=True))
        for index, layer in enumerate(layers):
            self._wsp_handles.append(layer.register_forward_hook(save_layer(index + 1)))
        self._wsp_n_layers = len(layers)
        return {"layers": self._wsp_n_layers, "capture": "last prompt token; prefill only"}

    def pop_prompt_features(self):
        output = {}
        for request_id, layers in self._wsp_features.items():
            if len(layers) != self._wsp_n_layers + 1:
                raise RuntimeError(f"Missing prompt layers for request {request_id}.")
            array = np.stack([layers[index] for index in range(len(layers))])
            output[request_id] = {"shape": list(array.shape), "dtype": array.dtype.str, "data": array.tobytes()}
        self._wsp_features.clear()
        self._wsp_plan = []
        return output
