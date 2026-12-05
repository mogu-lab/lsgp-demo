"""
svi.py — Robust SVI subclass with sparse tqdm updates and NaN/Inf retry logic.
"""

import warnings

import jax
import jax.numpy as jnp
import jax.random as jrandom
from jax import lax
from tqdm import tqdm
from numpyro.infer import SVI
from numpyro.infer.svi import SVIRunResult


class RobustSVI(SVI):
    """SVI subclass that extends the NumPyro base class with three additions:

    tqdm throttling
        pbar.update(1) is called every step so the bar always reflects true
        progress; tqdm's own mininterval (default 0.1 s) controls how often
        the display actually redraws.  The loss postfix is recomputed every
        *loss_window* steps as a mean over that window ("init loss / avg. loss [a–b]").

    NaN / Inf retry
        If a step produces NaN or Inf in the loss *or* in any parameter
        (which catches NaN gradients — corrupted params are the observable
        symptom), the step is retried up to *max_retries* times with a
        fresh key derived by folding the retry index into the pre-step key.
        If all retries fail the step is skipped (params unchanged) and a
        warning is emitted.  Only active in the progress-bar (Python-loop)
        path; the lax.scan path (progress_bar=False) does not support it.

    KeyboardInterrupt handling
        Ctrl-C stops the loop cleanly and returns whatever has been
        accumulated so far rather than raising.  Only active in the
        progress-bar path.
    """

    def run(
        self,
        rng_key,
        num_steps,
        *args,
        progress_bar=True,
        stable_update=False,
        forward_mode_differentiation=False,
        init_state=None,
        init_params=None,
        loss_window=50,
        max_retries=10,
        **kwargs,
    ):
        if num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")

        def body_fn(svi_state, _):
            if stable_update:
                return self.stable_update(
                    svi_state, *args,
                    forward_mode_differentiation=forward_mode_differentiation,
                    **kwargs,
                )
            else:
                return self.update(
                    svi_state, *args,
                    forward_mode_differentiation=forward_mode_differentiation,
                    **kwargs,
                )

        # initialise from a stored state (resumable training) or from scratch
        if init_state is not None:
            svi_state = init_state
        else:
            svi_state = self.init(rng_key, *args, init_params=init_params, **kwargs)
        
        if not progress_bar:
            # no progress bar: use lax.scan for maximum throughput (no Python
            # overhead per step); retry and interrupt are not supported here
            svi_state, losses = lax.scan(body_fn, svi_state, None, length=num_steps)
            return SVIRunResult(self.get_params(svi_state), svi_state, losses)

        # progress_bar=True: Python loop so we can update tqdm, retry bad steps,
        # and catch KeyboardInterrupt; JIT-compile body_fn once up front
        jit_body_fn = jax.jit(body_fn)

        losses = []
        last_postfix_step = 0   # tracks the start index of the current postfix window
        pbar = tqdm(total=num_steps)

        try:
            for i in range(num_steps):
                # save the pre-step state so retries always start from the same params
                pre_state = svi_state

                accepted = False
                for retry in range(max_retries + 1):
                    # retry 0: use the state as-is; subsequent retries fold the
                    # retry index into the key to get a different random draw
                    # without changing any parameter values
                    candidate = (
                        pre_state if retry == 0
                        else pre_state._replace(rng_key=jrandom.fold_in(pre_state.rng_key, retry))
                    )
                    new_state, loss = jit_body_fn(candidate, None)

                    # NaN in the loss catches divergence; NaN in params catches the
                    # case where a NaN gradient silently corrupted the Adam moments
                    loss_ok = bool(jnp.isfinite(loss))
                    params_ok = all(
                        bool(jnp.all(jnp.isfinite(v)))
                        for v in jax.tree_util.tree_leaves(self.get_params(new_state))
                    )
                    if loss_ok and params_ok:
                        accepted = True
                        break

                if accepted:
                    svi_state = new_state
                else:
                    # all retries failed; stop and return whatever was accumulated
                    warnings.warn(
                        f"\nStep {i}: NaN/Inf persisted after {max_retries} retries; "
                        "stopping early.",
                        stacklevel=2,
                    )

                    break

                # device_get moves the scalar from the accelerator to host
                losses.append(jax.device_get(loss))

                # advance the bar by 1 every step so it always reflects true
                # progress; tqdm's mininterval throttles the actual redraw
                pbar.update(1)

                # recompute postfix every loss_window steps; filter NaN when
                # using stable_update (x == x is False for NaN)
                if (i + 1) % loss_window == 0:
                    window = losses[last_postfix_step : i + 1]
                    valid = [x for x in window if x == x]
                    avg = sum(valid) / len(valid) if valid else float("nan")
                    pbar.set_postfix_str(
                        "init loss: {:.4f}, avg. loss [{}-{}]: {:.4f}".format(
                            losses[0], last_postfix_step + 1, i + 1, avg
                        ),
                        refresh=False,
                    )
                    last_postfix_step = i + 1

        except KeyboardInterrupt:
            print("\nInterrupted.")

        if pbar is not None:
            # flush any remaining steps not captured by the last postfix window
            if len(losses) > last_postfix_step:
                window = losses[last_postfix_step:]
                valid = [x for x in window if x == x]
                avg = sum(valid) / len(valid) if valid else float("nan")

                pbar.set_postfix_str(
                    "init loss: {:.4f}, avg. loss [{}-{}]: {:.4f}".format(
                        losses[0], last_postfix_step + 1, len(losses), avg
                    ),
                    refresh=False,
                )

            pbar.close()

        return SVIRunResult(self.get_params(svi_state), svi_state,
                            jnp.stack(losses) if losses else jnp.empty(0))
