"""Stress test: a vision reader's batched image prefill (ReaderRunner's batcher, on its own CUDA stream) against the
engine decoding other requests at the same time (default stream). Built to reproduce and regress cross-stream memory
errors (12-17, W7900D: an illegal memory access in a side-stream evaluation run, and 17 minutes later in a single-stream
process of other code on the same GPU; neither reproduced here in 140 iterations and 27 evaluation runs).

One process runs --iters iterations; each one sends --requests multimodal requests at once: random image sizes and
content, random questions, every request decoding --min-tokens..--max-tokens tokens (no stop: "\\n\\n" and token 0
are banned with a logit bias), so decoding overlaps the image prefills of the requests still arriving. A CUDA memory
error is sticky and ends the process: run it in a shell loop and count non-zero exits (see the end of the output).

python benchmarks/stress_reader_prefill.py --model READER_DIR --iters 20 --requests 48
  --no-stream       prefill on the default stream (the comparison)
  --mem-fraction F  cap the process (allocator pressure: cached blocks are released and reused more often)
  --check           every request also prefilled alone afterwards on the default stream: states must match the
                    batched ones to fp rounding (catches silent corruption, not only crashes)
READER_DIR: an exported reader directory (python -m rwkvtune.vision.reader.export --ckpt last.pt --rwkv G1M.pth
--qwen QWEN_DIR --out READER_DIR --link).
"""
import argparse
import asyncio
import base64
import io
import os
import random
import sys
import threading
import time

import torch


def image_urls(n, seed, lo=200, hi=1400):
    from PIL import Image
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    urls = []
    for _ in range(n):
        w, h = rng.randint(lo, hi), rng.randint(lo, hi)
        small = torch.randint(0, 256, (max(1, h // 16), max(1, w // 16), 3), generator=g, dtype=torch.uint8)
        im = Image.fromarray(small.numpy()).resize((w, h), Image.BILINEAR)   # smooth content, compressible
        buf = io.BytesIO()
        im.save(buf, format='PNG')
        urls.append('data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'))
    return urls


def message(url, question, image_first):
    from rwkvserve.api.protocol import ChatMessage
    text, image = {'type': 'text', 'text': question}, {'type': 'image_url', 'image_url': {'url': url}}
    return [ChatMessage(role='user', content=[image, text] if image_first else [text, image])]


async def iteration(runner, engine, urls, args, it, rng):
    loop = asyncio.get_running_loop()
    words = 'what which where how many colour text left right top bottom shown image chart value name'.split()
    stats = {'tokens': 0, 'prefill_s': 0.0}

    async def one(i):
        url = rng.choice(urls)
        q = ' '.join(rng.choice(words) for _ in range(rng.randint(3, 40))) + '?'
        rendered = runner.render(message(url, q, rng.random() < 0.5))
        pixels = await loop.run_in_executor(None, runner.load_images, rendered, 0)
        end = runner.prefill_end(rendered)
        state = await runner.prefill_async(rendered, 0, None, pixels, end)
        n = rng.randint(args.min_tokens, args.max_tokens)
        queue = await engine.add_request(f'{it}.{i}', rendered.keys[end:], {
            'max_tokens': n, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'logit_bias': {261: -100.0, 0: -100.0},
            'stop': [], 'stop_token_ids': []}, cached_state=state, cache_key=rendered.keys)
        while True:
            delta = await queue.get()
            if delta.finish_reason == 'error':
                raise RuntimeError(delta.error)
            if delta.finish_reason:
                break
        stats['tokens'] += n
        if args.check:
            return rendered, end, state
        return None

    out = await asyncio.gather(*(one(i) for i in range(args.requests)))
    if args.check:   # the same prefills alone, default stream: equal to fp rounding of the batch shapes
        worst = 0.0
        for rendered, end, state in out:
            from rwkvserve.inference.vision_reader import PrefillJob
            ref = runner.prefill_batch([PrefillJob(rendered, 0, None, None, end)])[0]
            for a, b in zip(state, ref):
                for k in a:
                    d = (a[k].float() - b[k].float()).abs().max().item() / (b[k].float().abs().max().item() + 1e-6)
                    worst = max(worst, d)
        stats['check_rel'] = worst
    return stats


async def main_async(args):
    from rwkvserve.engine.core import RWKVEngine
    from rwkvserve.inference.vision_reader import ReaderRunner
    runner = ReaderRunner.from_pretrained(args.model, device='cuda')
    runner.prefill_stream = not args.no_stream
    runner.batch_images = args.batch_images
    engine = RWKVEngine(runner.model, runner.tokenizer, max_batch_size=args.max_batch, state_cache=None)
    engine.start()
    urls = image_urls(args.images, args.seed)
    rng = random.Random(args.seed)
    print(f'stress: stream={"side" if runner.prefill_stream else "default"} requests={args.requests} '
          f'tokens={args.min_tokens}-{args.max_tokens} max_batch={args.max_batch} mem_fraction={args.mem_fraction}',
          flush=True)
    # A GPU fault must end the process at once with a non-zero exit (a loop counts exits): an error raised inside an
    # iteration exits 3; a hang (a request that never finishes after the engine thread died, or a synchronize that
    # never returns) exits 4 after --hang-timeout seconds without a finished iteration. os._exit skips the teardown,
    # which can itself hang or abort after a fault.
    progress = {'t': time.time()}

    def watchdog():
        while time.time() - progress['t'] < args.hang_timeout:
            time.sleep(2)
        print(f'STRESS HANG: no finished iteration for {args.hang_timeout:.0f}s', flush=True)
        os._exit(4)
    threading.Thread(target=watchdog, daemon=True).start()
    for it in range(args.iters):
        t0 = time.time()
        try:
            s = await iteration(runner, engine, urls, args, it, rng)
            torch.cuda.synchronize()
        except Exception as e:   # noqa: BLE001 - any failure ends the run
            print(f'STRESS FAIL iter {it}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ""}', flush=True)
            sys.excepthook(type(e), e, e.__traceback__)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
        progress['t'] = time.time()
        b = runner.batcher.stats
        print(f'iter {it} ok {time.time() - t0:.1f}s tokens {s["tokens"]} prefill batches {b["batches"]} '
              f'(max {b["max_jobs"]} jobs)' + (f' check rel {s["check_rel"]:.2e}' if 'check_rel' in s else ''),
              flush=True)
    engine.stop_background_loop()
    print('STRESS PASS', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--requests', type=int, default=48)
    ap.add_argument('--min-tokens', type=int, default=16)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--max-batch', type=int, default=32)
    ap.add_argument('--batch-images', type=int, default=8)
    ap.add_argument('--images', type=int, default=24)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-stream', action='store_true')
    ap.add_argument('--mem-fraction', type=float, default=0)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--hang-timeout', type=float, default=300, help='exit 4 after this many seconds without progress')
    ap.add_argument('--csan', action='store_true', help="PyTorch's CUDA sanitizer, also in the prefill thread")
    args = ap.parse_args()
    if args.csan:   # its dispatch mode is per thread: enter it in the batcher's thread too
        import torch.cuda._sanitizer as csan
        from rwkvserve.inference.vision_reader import PrefillBatcher
        csan.enable_cuda_sanitizer()
        loop = PrefillBatcher._loop

        def loop_with_csan(self):
            with csan.cuda_sanitizer.dispatch:
                loop(self)
        PrefillBatcher._loop = loop_with_csan
    if args.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    from rwkvserve.api import vision_chat
    vision_chat.MAX_IMAGE_PIXELS = 1 << 40
    asyncio.run(main_async(args))


if __name__ == '__main__':
    sys.exit(main())
