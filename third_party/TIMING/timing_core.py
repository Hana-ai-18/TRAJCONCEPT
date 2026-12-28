import torch


class OUR:
    def __init__(self, model):
        self.model = model

    def attribute_random_time_segments_one_dim_same_for_batch(
        self,
        inputs: torch.Tensor,
        baselines: torch.Tensor,
        targets: torch.Tensor,
        additional_forward_args,
        n_samples: int = 50,
        num_segments: int = 3,
        max_seg_len: int = None,
        min_seg_len: int = None,
    ):
        if inputs.shape != baselines.shape:
            raise ValueError("Inputs and baselines must have the same shape.")

        B, T, D = inputs.shape
        device = inputs.device

        data_mask = additional_forward_args[0]

        alphas = torch.linspace(0, 1 - 1 / n_samples, n_samples, device=device).view(-1, 1, 1, 1)
        
        expanded_inputs = inputs.unsqueeze(0)
        expanded_baselines = baselines.unsqueeze(0)
        interpolated_inputs = expanded_baselines + alphas * (expanded_inputs - expanded_baselines)
        
        if max_seg_len is None:
            max_seg_len = T

        if min_seg_len is None:
            min_seg_len = 1

        dims = torch.randint(0, D, (n_samples, B, num_segments), device=device)
        seg_lens = torch.randint(min_seg_len, max_seg_len+1, (n_samples, B, num_segments), device=device)
        
        t_starts = (torch.rand(n_samples, B, num_segments, device=device) * (T - seg_lens)).long()

        time_mask = torch.ones_like(interpolated_inputs)

        batch_indices = torch.arange(B, device=device)
        sample_indices = torch.arange(n_samples, device=device)

        for s in range(num_segments):
            max_len = seg_lens[:,:,s].max()
            base_range = torch.arange(max_len, device=device)
            base_range = base_range.unsqueeze(0).unsqueeze(0)
            
            indices = t_starts[:,:,s].unsqueeze(-1) + base_range

            end_points = t_starts[:,:,s] + seg_lens[:,:,s]
            end_points = end_points.unsqueeze(-1)

            valid_indices = (indices < end_points) & (indices < T)
            time_mask[sample_indices.view(-1,1,1), batch_indices.view(1,-1,1), indices * valid_indices, dims[:,:,s].unsqueeze(-1)] = 0

        fixed_inputs = expanded_inputs.detach()
        masked_inputs = time_mask * interpolated_inputs + (1 - time_mask) * fixed_inputs
        masked_inputs.requires_grad = True

        predictions = self.model(
            masked_inputs.view(-1, T, D),
            mask=None,
            timesteps=None,
            return_all=additional_forward_args[2],
        )
        if predictions.dim() == 1:
            predictions = predictions.unsqueeze(-1)
        predictions = predictions.view(n_samples, B, -1)

        gathered = predictions.gather(
            dim=2, index=targets.unsqueeze(0).unsqueeze(-1).expand(n_samples, B, 1)
        ).squeeze(-1)

        total_for_target = gathered.sum()
        
        grad = torch.autograd.grad(outputs=total_for_target, inputs=masked_inputs, retain_graph=True)[0]
        grad[time_mask == 0] = 0

        grads = grad.sum(dim=0)
        final_attr = grads * (inputs - baselines) / (time_mask.sum(dim=0) + torch.finfo(torch.float16).eps)
            
        return final_attr
