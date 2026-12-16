"""Tail batches and epoch-boundary resume for single-GPU Transformers 4.51.3."""
import math

class V2TrainerMixin:
    def set_initial_training_values(self, args, dataloader, total_train_batch_size):
        if args.world_size != 1 or args.per_device_train_batch_size != 1:
            raise ValueError('V2 supports single GPU and microbatch 1 only')
        n = len(dataloader)
        updates = math.ceil(n / args.gradient_accumulation_steps)
        steps = args.max_steps if args.max_steps > 0 else math.ceil(args.num_train_epochs * updates)
        epochs = math.ceil(steps / updates) if args.max_steps > 0 else math.ceil(args.num_train_epochs)
        self.v2_updates_per_epoch = updates
        return epochs, updates, n, n * epochs, args.max_steps < 0, n, steps

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, count = super().get_batch_samples(epoch_iterator, num_batches, device)
        if batches:
            import json
            from pathlib import Path
            with (Path(self.args.output_dir) / 'v2_batch_trace.jsonl').open('a') as f:
                f.write(json.dumps({'global_step_before': self.state.global_step, 'indices': [int(i) for b in batches for i in b['v2_index'].tolist()]}) + '\n')
        self.v2_loss_scale = self.args.gradient_accumulation_steps / len(batches) if batches else 1.0
        return batches, count

    def v2_adjust_loss(self, loss, model):
        return loss * getattr(self, 'v2_loss_scale', 1.0) if model.training else loss


def check_resume_boundary(checkpoint, examples, accumulation=10):
    if not checkpoint: return
    import json
    from pathlib import Path
    state = json.loads((Path(checkpoint) / 'trainer_state.json').read_text())
    updates = math.ceil(examples / accumulation)
    if state['global_step'] % updates:
        raise ValueError('V2 resumes only at saved full-epoch boundaries')
