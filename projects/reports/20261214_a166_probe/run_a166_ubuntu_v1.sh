#!/usr/bin/env bash
set -euo pipefail
base=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
pin=540bfeeeda8595b5708f6f1c8e7d84f303d12c1b
gpu=${A166_GPU:-1}
output=${A166_OUTPUT:-/data0/lzy/ZAPS-results/diag_a166_sr_common_descent_probe}
python_bin=${A161_ANCHOR_PYTHON:-/home/lzy/anaconda3/bin/python}
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git clone -q --shared --no-checkout "$base" "$scratch/repo"
cd "$scratch/repo"
if ! git cat-file -e "$pin^{commit}"; then
  ref=refs/heads/lzy75/a164-alpha-diag-k1
  timeout -k 5 40 git fetch --no-tags https://github.com/lzy75/ZAPS.git "$ref" ||
    timeout -k 5 40 git fetch --no-tags ssh://git@ssh.github.com:443/lzy75/ZAPS.git "$ref"
fi
git checkout -q --detach "$pin"
git apply --whitespace=nowarn - <<'A166_PATCH'
--- /dev/null
+++ b/projects/a165_a164_reference.json
@@ -0,0 +1,182 @@
+{
+  "00000": {
+    "image_sha256": "071e0ff9f5f3b19fa6b5c9d1aba03374dea5f8541b174410c6b49ce78fa5858e",
+    "observation_sha256": "037d264eae1d7d6b9802bcb50b64108604f207b733642e0c1c1c4524244ec3be",
+    "metrics": {
+      "scalar": {
+        "psnr": 22.464813760299563,
+        "ssim": 0.6461360454559326,
+        "lpips": 0.42354607582092285,
+        "raw_mse": 0.02245379545843615
+      },
+      "alpha_k1": {
+        "psnr": 22.43365702036773,
+        "ssim": 0.643531084060669,
+        "lpips": 0.4145374894142151,
+        "raw_mse": 0.022620253296638238
+      }
+    }
+  },
+  "00001": {
+    "image_sha256": "1d65095a3afcd0f54d93156ba264afaf4c668ad4134045db3f7d45cee1bb7ccb",
+    "observation_sha256": "acccab0e8ca2dd6ba4c6054c0d966fe87fdd7ff4fc7a66dc6c1588e7774287ff",
+    "metrics": {
+      "scalar": {
+        "psnr": 24.55067166423894,
+        "ssim": 0.691085159778595,
+        "lpips": 0.4819425344467163,
+        "raw_mse": 0.013990273581518303
+      },
+      "alpha_k1": {
+        "psnr": 24.53534238178099,
+        "ssim": 0.6889459490776062,
+        "lpips": 0.4859820306301117,
+        "raw_mse": 0.014042255358705643
+      }
+    }
+  },
+  "00002": {
+    "image_sha256": "6f53f68fd82d8f28965a70aa5a2be5c852b79db7f2e8ba05b4d24ca1eaa9ae80",
+    "observation_sha256": "5ff4569fa3d508f507e06938b69d75c6163fafb04a02a65da1fa90bdf9b119e7",
+    "metrics": {
+      "scalar": {
+        "psnr": 26.352737992528393,
+        "ssim": 0.702381432056427,
+        "lpips": 0.32016801834106445,
+        "raw_mse": 0.009186529971462236
+      },
+      "alpha_k1": {
+        "psnr": 26.328639255689605,
+        "ssim": 0.6983749866485596,
+        "lpips": 0.3273835778236389,
+        "raw_mse": 0.00923659149128891
+      }
+    }
+  },
+  "00003": {
+    "image_sha256": "0bf703fee114c10aa78d791ea2fe47383ff2545616aa0919e9d4503390a7dac7",
+    "observation_sha256": "db07ef5a20ee959cb4a836788733ffdbd0fba311ce5acdc3d9d4446c5fba3e5f",
+    "metrics": {
+      "scalar": {
+        "psnr": 22.658563250758107,
+        "ssim": 0.6836369633674622,
+        "lpips": 0.4513169527053833,
+        "raw_mse": 0.02151286288173498
+      },
+      "alpha_k1": {
+        "psnr": 22.643280570106043,
+        "ssim": 0.6829143166542053,
+        "lpips": 0.4510836899280548,
+        "raw_mse": 0.021586293985915467
+      }
+    }
+  },
+  "00004": {
+    "image_sha256": "07bef7b7c9af48fbb5cdfd23766b62e05f1537aeecefee49597be50faddb861c",
+    "observation_sha256": "41d2640b2331614c9dbc5544d8f80fe492acce2d8a2d0769f0d5ca4f5cad78c6",
+    "metrics": {
+      "scalar": {
+        "psnr": 28.151515264624287,
+        "ssim": 0.679807722568512,
+        "lpips": 0.3671393096446991,
+        "raw_mse": 0.006081416911972417
+      },
+      "alpha_k1": {
+        "psnr": 28.085536822421663,
+        "ssim": 0.6755836606025696,
+        "lpips": 0.3696208894252777,
+        "raw_mse": 0.006174400416792042
+      }
+    }
+  },
+  "00005": {
+    "image_sha256": "64dfd92b40893937b8165e222f41e1737a4b6e65838c4504051d384eda3b2538",
+    "observation_sha256": "31147345dccaec6a0a6bb7722f2d727d3d09393d3da4743171ce0f518a1f0100",
+    "metrics": {
+      "scalar": {
+        "psnr": 13.550356801974095,
+        "ssim": 0.27053284645080566,
+        "lpips": 0.8527180552482605,
+        "raw_mse": 0.1751592824870315
+      },
+      "alpha_k1": {
+        "psnr": 13.54722644325201,
+        "ssim": 0.27023789286613464,
+        "lpips": 0.8537270426750183,
+        "raw_mse": 0.17528874161044863
+      }
+    }
+  },
+  "00006": {
+    "image_sha256": "29ca68dcf9328111f01cf89bcc3474726c327b46408e87196ac140044c80f831",
+    "observation_sha256": "1a6d8ab6bfe4bf43d2804a02a6204d87587942cbf5e5d58d05abbfef62f5e563",
+    "metrics": {
+      "scalar": {
+        "psnr": 17.4418432946337,
+        "ssim": 0.5091989636421204,
+        "lpips": 0.6044628024101257,
+        "raw_mse": 0.07165870550867444
+      },
+      "alpha_k1": {
+        "psnr": 17.43645462755377,
+        "ssim": 0.5084845423698425,
+        "lpips": 0.6037391424179077,
+        "raw_mse": 0.07174764799265053
+      }
+    }
+  },
+  "00007": {
+    "image_sha256": "8e6596ea919c2b8fdc3bc3f432da3e391f433c8d072aee5a2b371df313d3d046",
+    "observation_sha256": "865d4a786c74e62032bbd9aacba45968fe95d3b795bdbf938927e868cf8a3427",
+    "metrics": {
+      "scalar": {
+        "psnr": 23.55899842948594,
+        "ssim": 0.6514284014701843,
+        "lpips": 0.2180907428264618,
+        "raw_mse": 0.01747073452636239
+      },
+      "alpha_k1": {
+        "psnr": 23.547197641451856,
+        "ssim": 0.6494948863983154,
+        "lpips": 0.21818402409553528,
+        "raw_mse": 0.01751964997142452
+      }
+    }
+  },
+  "00008": {
+    "image_sha256": "72612ffea7347fb104101be677535f045a649af2893a8dbea4d80dabed52f194",
+    "observation_sha256": "30a6374ec0aa70ef2481b63abc5c5cba0250679d9d1e748c5214d20a10c42e50",
+    "metrics": {
+      "scalar": {
+        "psnr": 23.86177068453069,
+        "ssim": 0.6220123171806335,
+        "lpips": 0.48335495591163635,
+        "raw_mse": 0.016313521408243947
+      },
+      "alpha_k1": {
+        "psnr": 23.838617098698247,
+        "ssim": 0.6210512518882751,
+        "lpips": 0.4790281057357788,
+        "raw_mse": 0.016402193792545285
+      }
+    }
+  },
+  "00009": {
+    "image_sha256": "ff52546b96dde9c5f35771516079546b58bdd58e43ece6d3085cb3ec3ae0f33a",
+    "observation_sha256": "6b39e53dd7d41600595c29d6aa8446bb845c078b2ccf783283e7e1ccea387104",
+    "metrics": {
+      "scalar": {
+        "psnr": 26.655834701760863,
+        "ssim": 0.8787906765937805,
+        "lpips": 0.24620214104652405,
+        "raw_mse": 0.00856177715370604
+      },
+      "alpha_k1": {
+        "psnr": 26.631981184188692,
+        "ssim": 0.875755786895752,
+        "lpips": 0.25167354941368103,
+        "raw_mse": 0.008607565979219944
+      }
+    }
+  }
+}
--- a/projects/utils/diag_a161_paper_table_completion.py
+++ b/projects/utils/diag_a161_paper_table_completion.py
@@ -434,7 +434,7 @@
             allowed = ('preflight_passed',) if paired else ('preflight_passed','complete')
             rules.require(gates.get('preflight')=='passed' and previous['status'] in allowed,
                           'Preflight or previous production failed. Preserve it and choose a new run ID.')
-        journal = dict(experiment={'anchored-subband': 'A162', 'sign-projection': 'A163', 'alpha-diag': 'A164'}.get(stage_dir, 'A161'),
+        journal = dict(experiment={'anchored-subband': 'A162', 'sign-projection': 'A163', 'alpha-diag': 'A166'}.get(stage_dir, 'A161'),
                        stage=args.stage, phase=args.phase,
                        started=time_utc(), status='running')
         execution = dict(rows=[], failed_row=None, operation='setup', active_case=None)
--- a/projects/utils/a164_alpha_diag.py
+++ b/projects/utils/a164_alpha_diag.py
@@ -10,7 +10,7 @@
 CURVATURE_FLOOR = 1e-24
 
 
-def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
+def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response, fit_parity=None, probe=False):
     import torch
 
     assert_devices(zaps.device, clean=clean, native_direction=q, residual=residual,
@@ -63,7 +63,19 @@
             with torch.set_grad_enabled(grad_enabled):
                 return gamma * q, point, counts
 
-        full_error = _observed_tensor(error, clean_response, op)
+        fit = validation = None
+        if fit_parity is not None:
+            height, width = clean_response.shape[-2:]
+            coords = torch.arange(height, device=r.device)[:, None] + torch.arange(width, device=r.device)[None, :]
+            fit = ((coords % 2) == fit_parity).expand_as(clean_response).reshape_as(r)
+            require(r.numel() == clean_response.numel() and bool(fit.any()) and
+                    bool((~fit).any()), 'A165 requires full SR observations and two nonempty partitions')
+            validation = ~fit
+            point['fit_parity'] = fit_parity
+        if probe and fit is None:
+            return fallback('PROBE_POSITION_NOT_SELECTED')
+        full_error = _observed_tensor((scalar_error if probe else error) * fit if fit is not None else error,
+                                      clean_response, op)
         image_gradient = op.transpose(full_error.to(clean_response.dtype)) / scale
         counts['module_adjoint_actions'] += 1
         counts['module_dwt_analysis'] += 1
@@ -71,7 +83,7 @@
         grad_energy = _dot(gradient, gradient)
         if not math.isfinite(grad_energy):
             return fallback('NONFINITE_GRADIENT')
-        if grad_energy == 0.:
+        if grad_energy == 0. and not probe:
             return fallback('ZERO_PROXY_GRADIENT')
 
         c_double = c.detach().double()
@@ -79,6 +91,27 @@
         c_scale = max(c_max, C_SCALE_FLOOR)
         point['c_scale'] = c_scale
         c_tilde = c_double / c_scale
+        if probe:
+            other_error = _observed_tensor(scalar_error * validation, clean_response, op)
+            other_image_gradient = op.transpose(other_error.to(clean_response.dtype)) / scale
+            counts['module_adjoint_actions'] += 1
+            counts['module_dwt_analysis'] += 1
+            g_a = c_tilde * gradient.double()
+            g_b = c_tilde * zaps.dwt.analysis(other_image_gradient).double()
+            point.update(probe_Ht=1, probe_analysis=1, probe_H=0, probe_synthesis=0)
+            from utils.a166_common_descent import compare
+            def apply_direction(coefficient):
+                point['probe_synthesis'] += 1
+                return synthesize(coefficient.to(p0.dtype) * support)
+            def observe(image):
+                point['probe_H'] += 1
+                return _informative(op.H(image / scale), op).double()
+            def actual(candidate):
+                point['probe_H'] += 1
+                return secant(candidate) - target
+            point['probe'] = compare(g_a, g_b, c_tilde, fit, scalar_delta,
+                                     scalar_error, apply_direction, observe, actual)
+            return fallback('SHADOW_PROBE')
         direction_double = (c_tilde * c_tilde) * gradient.detach().double()
         if not bool(torch.isfinite(direction_double).all()):
             return fallback('NONFINITE_DIRECTION')
@@ -96,7 +129,8 @@
         # H is linear. Evaluating H(W^T v / sqrt(alpha_bar)) directly avoids secant cancellation.
         point['curvature_H'] = 1
         response = _informative(op.H(synthesize(direction) / scale), op).double()
-        curvature = _dot(response, response)
+        fit_response = response if fit is None else response[fit]
+        curvature = _dot(fit_response, fit_response)
         point['curvature'] = curvature
         if not math.isfinite(curvature):
             return fallback('NONFINITE_CURVATURE')
@@ -131,6 +165,12 @@
         point['proposed_proxy'] = final
         if not final < anchor_proxy:
             return fallback('MEASURED_PROXY_NOT_DESCENT')
+        if validation is not None:
+            for label, mask in (('fit', fit), ('validation', validation)):
+                before, after = scalar_error[mask], candidate_error[mask]
+                point[label + '_proxy_drop'] = .5 * (_dot(before, before) - _dot(after, after))
+            if point['validation_proxy_drop'] <= 0:
+                return fallback('VALIDATION_NOT_DESCENT')
         proxy_drop = anchor_proxy - final
         point.update(status='ALPHA_K1_ACCEPTED', reason='MEASURED_DESCENT',
                      proxy_final=final, proxy_drop=proxy_drop,
--- a/projects/utils/diag_a164_alpha_diag.py
+++ b/projects/utils/diag_a164_alpha_diag.py
@@ -10,12 +10,13 @@
 PARENT = '524c22361b918db4cb9a35e53f431544b913cff1'
 ANCESTOR = 'c5d59448315d161f0ad01685989aec03d4a36b6b'
 PRESET, PRESETS, IMAGES = a162.PRESET, a162.PRESETS, a162.IMAGES
-ARMS = ('scalar', 'K1', 'alpha_k1')
+PRESETS = {PRESET: (('imagenet', 'super_resolution'),)}
+ARMS = ('scalar', 'alpha_k1', 'split_alpha_k1')
 PHASES = ('prefix', *ARMS)
-CARD = a162.PROJECTS/'experiment_cards/A164_alpha_diag_k1_v1.md'
+CARD = a162.PROJECTS/'experiment_cards/A166_common_descent_probe_v1.md'
 REFERENCE = a162.REFERENCE
 REFERENCE_SHA256 = 'fc7913075b1e40ec13eb1413c9a05a5975adfa5d1eac5110c297b825d18e6e2f'
-CONTROLS = dict(arms=list(ARMS), variable='diagonal_multiplier_alpha',
+CONTROLS = dict(arms=list(ARMS), variable='common_descent_shadow_probe',
                 normalization='max_abs_c_clamped_1e-12',
                 line_search='exact_FP64_linear_operator_response',
                 curvature_floor=method.CURVATURE_FLOOR,
@@ -37,7 +38,19 @@
     require(shutil.disk_usage(root).free >= 3 * 1024**3, 'Need at least 3 GiB for A164 artifacts')
     paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                           dict(alpha_k1=CONTROLS, reference=paired.file_id(REFERENCE, REFERENCE_SHA256)),
-                          configure=a162.configured_cells, imagenet_observer=a162.imagenet_observation)
+                          configure=configured_cells, imagenet_observer=a162.imagenet_observation)
+
+
+def configured_cells(args, manifest, presets):
+    cells = a162.configured_cells(args, manifest, presets)
+    history = paired.protocol.read(a162.PROJECTS/'a165_a164_reference.json')
+    for case in cells[0]['cases']:
+        item = history[case['image_id']]
+        require(case['image_sha256'] == item['image_sha256'] and
+                case['historical_y_sha256'] == item['observation_sha256'], 'A164 input identity differs')
+        case['historical_quality'] = item['metrics']
+    cells[0]["cases"] = cells[0]["cases"][:1]
+    return cells
 
 
 class AlphaDiagCase(runtime.PresetCase):
@@ -47,10 +60,22 @@
         self.arms = ARMS[offset:] + ARMS[:offset]
 
     def response_update(self, arm):
-        return method.update if arm == 'alpha_k1' else None
+        if arm != 'split_alpha_k1':
+            return method.update if arm == 'alpha_k1' else None
+        step = 0
+        def split(*args, **kwargs):
+            nonlocal step
+            parity = step % 2 if step in (4, 14, 24) else None
+            result = method.update(*args, **kwargs, fit_parity=parity, probe=True)
+            step += 1
+            delta, point, counts = result
+            if point['status'] == 'ALPHA_K1_ACCEPTED':
+                point['status'] = 'SPLIT_ALPHA_K1_ACCEPTED'
+            return delta, point, counts
+        return split
 
     def verify_suffix(self, arm, trace, counts, observation):
-        if arm != 'alpha_k1':
+        if arm == 'scalar':
             return super().verify_suffix(arm, trace, counts, observation)
         p0.verify_trace(self.native_arm('scalar'), [dict(pt, status='CLOSED_SCALAR') for pt in trace],
                         self.grid, observation['effective_measurements'])
@@ -58,7 +83,9 @@
         for pt in trace:
             require(pt['scalar_check_H'] == 1 and 0 <= pt['candidate_H'] <= pt['candidate_synthesis'] <=
                     pt['curvature_H'] <= 1, 'alpha_k1 probe ledger differs')
-            if pt['status'] == 'ALPHA_K1_ACCEPTED':
+            if pt['status'] in ('ALPHA_K1_ACCEPTED', 'SPLIT_ALPHA_K1_ACCEPTED'):
+                if arm == 'split_alpha_k1':
+                    require(pt['validation_proxy_drop'] > 0, 'A165 validation did not descend')
                 require(pt['candidate_H'] == 1 and pt['descent_dot'] > 0 and
                         pt['curvature'] > method.CURVATURE_FLOOR and pt['eta'] > 0 and
                         pt['proxy_final'] < min(pt['proxy_initial'], pt['scalar_proxy']) and
@@ -75,11 +102,17 @@
 
 def verify_alpha_ledger(trace, counts, grid, task):
     n = len(grid)
-    net_h = sum(pt['scalar_check_H'] + pt['curvature_H'] + pt['candidate_H'] for pt in trace)
-    net_synthesis = n + sum(pt['curvature_H'] + pt['candidate_synthesis'] for pt in trace)
-    changes = dict(base_H_actions=net_h, base_adjoint_actions=n, dwt_analysis=2*n, dwt_synthesis=net_synthesis)
+    net_h = sum(pt['scalar_check_H'] + pt['curvature_H'] + pt['candidate_H']
+                + pt.get('probe_H', 0) for pt in trace)
+    net_synthesis = n + sum(pt['curvature_H'] + pt['candidate_synthesis'] +
+                            pt.get('probe_synthesis', 0) for pt in trace)
+    gradients = n - sum(pt['reason'] == 'PROBE_POSITION_NOT_SELECTED' for pt in trace)
+    adjoints = gradients + sum(pt.get('probe_Ht', 0) for pt in trace)
+    analysis = n + gradients + sum(pt.get('probe_analysis', 0) for pt in trace)
+    changes = dict(base_H_actions=net_h, base_adjoint_actions=adjoints,
+                   dwt_analysis=analysis, dwt_synthesis=net_synthesis)
     if task == 'super_resolution':
-        changes.update(physical_backend_forwards=net_h+n, physical_vjp_attempts=n, physical_vjp_completed=n)
+        changes.update(physical_backend_forwards=net_h+adjoints, physical_vjp_attempts=adjoints, physical_vjp_completed=adjoints)
     baseline = dict(counts)
     for key, increment in changes.items():
         baseline[key] -= increment
@@ -94,56 +127,32 @@
 
 def finish_case(root, cell, row, adapter):
     a162.finish_case(root, cell, row, adapter, arms=ARMS)
+    require(all(item['passed'] for item in row['historical_replay'].values()), 'A164 scalar/alpha replay differs')
 
 
 def verify_budget(rows, total):
-    a162.verify_panel_budget(rows, total, PHASES, 'A164')
+    require(tuple(row['case']['image_id'] for row in rows) == IMAGES[:1] and
+            all(row['case']['task'] == 'super_resolution' for row in rows) and
+            total['forwards'] == total['forward_attempts'] == 360 and
+            total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == 12 and
+            total['input_vjp_attempts'] == total['input_jvp_attempts'] == 0,
+            'A165 panel or denoiser ledger differs')
 
 
 def screen(task, pairs, old_gain, history_passed, active, timing_ratio):
-    if not history_passed:
-        return dict(verdict='historical_replay_differs', flags=['historical_replay_differs'],
-                    k1_unconfirmed_metrics=None)
-
-    gain = pairs['alpha_k1_minus_scalar']
-    control = pairs['K1_minus_scalar']
-    motion = task == 'motion_deblur'
+    gain = pairs['split_alpha_k1_minus_scalar']
     psnr, ssim, lpips = (gain[metric] for metric in a162.QUALITY)
-    if motion:
-        directions = {'psnr': 1, 'ssim': 1, 'lpips': -1}
-        unconfirmed = [metric for metric, sign in directions.items()
-                       if sign * control[metric]['mean_delta'] <= 0]
-        meets_target = all(sign * gain[metric]['mean_delta'] >= .9 * max(
-            0., sign * old_gain[metric], sign * control[metric]['mean_delta'])
-            for metric, sign in directions.items())
-        control_flag = 'K1_gain_unconfirmed'
-    else:
-        unconfirmed = ['psnr'] if control['psnr']['mean_delta'] >= 0 else []
-        meets_target = psnr['mean_delta'] >= .10
-        control_flag = 'K1_SR_degradation_unconfirmed'
-
-    worst_case_regression = (psnr['worst']['delta'] < -.25 or ssim['worst']['delta'] < -.02 or
-                             lpips['worst']['delta'] > .03)
-    regression = (worst_case_regression or psnr['mean_delta'] < -.05 or
-                  ssim['mean_delta'] < -.002 or lpips['mean_delta'] > .003)
-    passes_quality = (meets_target and not worst_case_regression and psnr['wins'] >= 7 and
-                      ssim['mean_delta'] >= 0 and lpips['mean_delta'] <= 0)
-    flags = [flag for applies, flag in (
-        (not active, 'scalar_equivalent'),
-        (timing_ratio > 1.10, 'overhead_exceeds_gate'),
-        (regression, 'regression'),
-        (unconfirmed, control_flag),
-        (not passes_quality and not regression, 'below_screen'),
-    ) if applies]
-    return dict(verdict=flags[0] if flags else 'candidate', flags=flags, k1_unconfirmed_metrics=unconfirmed)
+    passed = (history_passed and active and psnr['mean_delta'] >= .10 and psnr['wins'] >= 8
+              and ssim['mean_delta'] >= 0 and lpips['mean_delta'] <= 0)
+    return 'candidate' if passed else 'below_screen'
 
 
 def trace_summary(points):
-    accepted = sum(pt['status'] == 'ALPHA_K1_ACCEPTED' for pt in points)
-    fallbacks = [pt for pt in points if pt['status'] != 'ALPHA_K1_ACCEPTED']
+    accepted = sum(pt['status'] == 'SPLIT_ALPHA_K1_ACCEPTED' for pt in points)
+    fallbacks = [pt for pt in points if pt['status'] != 'SPLIT_ALPHA_K1_ACCEPTED']
     stats = {}
     for key in ('eta', 'descent_dot', 'curvature', 'proxy_drop', 'relative_proxy_drop',
-                'relative_displacement', 'displacement_norm', 'predicted_gain'):
+                'relative_displacement', 'displacement_norm', 'predicted_gain', 'fit_proxy_drop', 'validation_proxy_drop'):
         values = [pt[key] for pt in points if pt.get(key) is not None and math.isfinite(pt[key])]
         stats[key] = dict(points=len(values), mean=mean(values) if values else None,
                           min_median_max=[min(values), median(values), max(values)] if values else None)
@@ -155,5 +164,14 @@
 
 
 def summarize(root, status, rows, config):
-    a162.summarize_panel(root, status, rows, config, title='A164', candidate='alpha_k1',
-                        screen_cell=screen, trace_summary=trace_summary)
+    from utils.paper_clock_alignment import write
+    points = [pt for row in rows if row['status'] == 'complete'
+              for pt in row['traces']['split_alpha_k1'] if 'probe' in pt]
+    require(status['status'] != 'complete' or len(points) == 3, 'A166 requires exactly three probe positions')
+    report = dict(status=status['status'], points=points,
+                  original_accepted=sum(p['probe']['original_split']['accepted'] is not None for p in points),
+                  common_accepted=sum(p['probe']['common_descent']['accepted'] is not None for p in points))
+    write(root/'A166_probe.json', report)
+    print('A166 PROBE', report, flush=True)
+    a162.summarize_panel(root, status, rows, config, title='A166', candidate='split_alpha_k1',
+                        screen_cell=screen, trace_summary=trace_summary, control="alpha_k1", cells=PRESETS[PRESET], images=IMAGES[:1])
--- a/projects/utils/diag_a162_anchored_subband.py
+++ b/projects/utils/diag_a162_anchored_subband.py
@@ -254,18 +254,21 @@
     summarize_panel(root, status, rows, config, title='A162', candidate='subband', screen_cell=screen)
 
 
-def summarize_panel(root, status, rows, config, *, title, candidate, screen_cell, trace_summary=None):
-    arms = ('scalar', 'K1', candidate)
+def summarize_panel(root, status, rows, config, *, title, candidate, screen_cell, trace_summary=None,
+                    control="K1", cells=None, images=IMAGES):
+    arms = ('scalar', control, candidate)
+    cells = PRESETS[PRESET] if cells is None else cells
+    planned = len(cells) * len(images)
     phases = ('prefix', *arms)
     comparisons = tuple((arm, ref) for ref, arm in combinations(arms, 2))
     completed = [row for row in rows if row['status'] == 'complete']
     offline = status.get('gates', {}).get('offline_operator_totals', depth.offline_operator_totals({}))
-    report = dict(status, completed_cases=len(completed), planned_cases=20,
+    report = dict(status, completed_cases=len(completed), planned_cases=planned,
                   study_identity={k: config.get(k) for k in ('code', 'card', 'manifest', 'reference', 'software', candidate)},
                   total_experiment_seconds=status['wall_seconds'] + status.get('cpu_preflight_seconds', 0.),
                   completed_sampling_seconds=sum(row['seconds'][phase] for row in completed for phase in phases),
                   configured_per_method=dict(forwards=300, optimizer_backwards=10),
-                  configured_per_experiment=dict(forwards=7200, optimizer_backwards=240),
+                  configured_per_experiment=dict(forwards=360*planned, optimizer_backwards=12*planned),
                   sampling_totals={k: sum(count.get(k, 0) for row in rows for count in row.get('counts', {}).values())
                                    for k in COUNTS}, costs_are_lower_bounds=status['status'] != 'complete',
                   offline_operator_totals=offline,
@@ -273,27 +276,27 @@
                                 for row in rows if row['status'] != 'complete'],
                   gpu_peak_reserved_bytes=max((row.get('gpu_peak_reserved_bytes', 0) for row in rows), default=0),
                   groups={})
-    lines = [f'{title} ImageNet SR4 and motion | {status["status"]} | {len(completed)}/20',
+    lines = [f'{title} ImageNet panel | {status["status"]} | {len(completed)}/{planned}',
              f'Wall seconds {report["total_experiment_seconds"]:.2f} | denoiser {report["sampling_totals"]["forwards"]} '
              f'| optimizer backward {report["sampling_totals"]["optimizer_backward_completed"]}',
              f'Completed-case sampling seconds {report["completed_sampling_seconds"]:.2f}']
     if 'error' in status:
         lines.append(status['error'])
-    for _, task in PRESETS[PRESET]:
+    for _, task in cells:
         members = [row for row in completed if row['group'] == f'imagenet_{task}']
         if not members:
             continue
         pairs = {f'{arm}_minus_{ref}': paired.paired(members, arm, ref) for arm, ref in comparisons}
         points = [pt for row in members for pt in row['traces'][candidate]]
         historical = [row['historical_replay'] for row in members]
-        old_gain = {m: mean(row['historical_quality']['K1'][m] - row['historical_quality']['scalar'][m]
+        old_gain = {m: mean(row['historical_quality'][control][m] - row['historical_quality']['scalar'][m]
                             for row in members) for m in QUALITY}
         ratio = median((r['seconds']['prefix'] + r['seconds'][candidate]) /
                        (r['seconds']['prefix'] + r['seconds']['scalar']) for r in members)
         observed = sum(pt['status'] == f'{candidate.upper()}_ACCEPTED' for pt in points)
         decision = (screen_cell(task, pairs, old_gain,
                                 all(item['passed'] for row in historical for item in row.values()), observed, ratio)
-                    if status['status'] == 'complete' and len(members) == 10 else 'incomplete')
+                    if status['status'] == 'complete' and len(members) == len(images) else 'incomplete')
         verdict = decision['verdict'] if isinstance(decision, dict) else decision
         group = dict(pairs=len(members), quality={arm: {metric: mean(row['metrics'][arm][metric] for row in members)
                     for metric in METRICS} for arm in arms}, paired=pairs, historical_K1_gain=old_gain,
@@ -336,7 +339,7 @@
     report['quality_screen'] = ('incomplete' if status['status'] != 'complete' else
                                 'candidate' if all(
                                     report['groups'].get(task, {}).get('verdict') == 'candidate'
-                                    for _, task in PRESETS[PRESET]) else 'joint_screen_not_met')
+                                    for _, task in cells) else 'joint_screen_not_met')
     lines.append('Offline gates H / Ht / Resizer forwards / physical VJP attempts / completed')
     for stage, ledger in offline.items():
         lines.append(f'  {stage}: ' + ' / '.join(str(ledger[key]) for key in depth.OFFLINE_COUNTS))
--- /dev/null
+++ b/projects/utils/a166_common_descent.py
@@ -0,0 +1,56 @@
+"""Fixed-state A166 diagnostics. Candidate updates never enter the sampling state."""
+import math
+
+
+def minimum_norm(g_a, g_b):
+    diff = g_b - g_a
+    denom = float(diff.square().sum())
+    weight = min(1., max(0., -float((g_a * diff).sum()) / denom)) if denom else 0.
+    return (1. - weight) * g_a + weight * g_b
+
+
+def compare(g_a, g_b, c, fit, anchor, error, synthesize, observe, actual):
+    import torch
+
+    def dot(a, b):
+        return float((a * b).sum())
+
+    def slopes(response):
+        return [dot(error[m], response[m]) for m in (fit, ~fit)]
+
+    def loss_change(actual_error):
+        return [0.5 * (dot(actual_error[m], actual_error[m]) - dot(error[m], error[m]))
+                for m in (fit, ~fit)]
+
+    paired = {}
+    for name, gradient in (('original_split', g_a), ('common_descent', minimum_norm(g_a, g_b))):
+        coef = -c * gradient
+        direction = synthesize(coef)
+        response = observe(direction)
+        slope = slopes(response)
+        curvature = [dot(response[m], response[m]) for m in (fit, ~fit)]
+        predicted_slope = [-dot(g_a, gradient), -dot(g_b, gradient)]
+        accepted = None
+        trials = 0
+        if name == 'original_split':
+            eta = -slope[0] / curvature[0] if slope[0] < 0 and curvature[0] > 1e-24 else 0.
+        else:
+            eta = min(-s / k for s, k in zip(slope, curvature)) if all(
+                s < 0 and k > 1e-24 for s, k in zip(slope, curvature)) else 0.
+        if math.isfinite(eta) and eta > 0:
+            for j in range(1 if name == 'original_split' else 9):
+                trials += 1
+                multiplier = eta / (2 ** j)
+                candidate = (anchor.double() + multiplier * direction.double()).to(anchor.dtype)
+                change = loss_change(actual(candidate))
+                if all(v < 0 for v in change):
+                    delta_norm = float((candidate.double() - anchor.double()).norm())
+                    anchor_norm = float(anchor.double().norm())
+                    accepted = dict(eta=multiplier, scale_fraction=2. ** -j, norm=delta_norm,
+                                    relative_norm=delta_norm / anchor_norm if anchor_norm else None,
+                                    loss_change=change)
+                    break
+        paired[name] = dict(initial_slope=slope, multiplier_gradient_slope=predicted_slope,
+                            curvature=curvature, raw_eta=eta if math.isfinite(eta) else None,
+                            trials=trials, accepted=accepted)
+    return paired
--- /dev/null
+++ b/projects/experiment_cards/A166_common_descent_probe_v1.md
@@ -0,0 +1,11 @@
+# A166 · 两半观测共同下降固定状态探针 v1
+
+2026-12-14 · 测测 · 实验方案。用户指定实现并交付服务器命令，不执行 GPU。
+
+父实验 A165 的 300 个位置全部回退。222 个位置的核验恶化抵消拟合收益的中位比例为 74.71%，来源为服务器回传。A166 固定 ImageNet SR4 00000、A164/A165 相同测量和标量前缀，检查末轮步序 4、14、24（从零开始）。两半在三个位置都按 A165 的偶数步掩码。影子探针不应用任何候选。保留原 α-K1 与标量作回放，合计 360 去噪前向、12 优化反向。额外物理调用单独入账。
+
+用实际物理响应报告原单半方向和两半最小范数梯度组合的初始斜率、曲率、解析倍率、实际接受倍率/折半比例、绝对及相对更新范数。共同方向的起始倍率取两半各自二次最优的较小值，最多折半八次。两半实算损失均严格下降才接受；这是诊断的假想接受，不改变标量轨迹。候选用同一实际标量锚点；原方向复用 A165 的单半预条件形式，因此仅用于固定状态的方向比较。数值和身份门控失败不解读。三点中至少两点共同方向通过且相对锚点范数大于 0.001，才建议另卡扩大机制检查。只有单点过线视为不确定；均不通过则停止该方向。画质不据此结论。
+
+## 评审记录
+
+未进行独立评审；用户在 A165 要求跳过评审，A166 仅为透明的固定状态诊断，是否授权 GPU 由用户自行执行。
A166_PATCH
git add -- projects
git -c user.name='ZAPS A165' -c user.email='zaps-a165@example.invalid' commit -qm 'A166 fixed-state common descent probe'
commit=$(git rev-parse HEAD)
mkdir -p "$output"
run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
git diff "$pin" "$commit" > "$run/a165.patch"
export PYTHONPATH="${A161_ANCHOR_GUIDED_PARENT:-$base}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
unset MKL_SERVICE_FORCE_INTEL
entry=projects/utils/diag_a161_paper_table_completion.py
args=(--root "$run" --pin "$commit" --preset imagenet-sr-motion)
if [[ -n ${A161_ANCHOR_IMAGENET_DIR:-} ]]; then args+=(--imagenet-dir "$A161_ANCHOR_IMAGENET_DIR"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_CHECKPOINT:-} ]]; then args+=(--imagenet-checkpoint "$A161_ANCHOR_IMAGENET_CHECKPOINT"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_PARENT:-} ]]; then args+=(--imagenet-parent "$A161_ANCHOR_IMAGENET_PARENT"); fi
printf 'A166 results: %s\n' "$run"
CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" alpha-diag preflight "${args[@]}" 2>&1 | tee "$run/preflight.log"
CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" alpha-diag run "${args[@]}" --gpu "$gpu" 2>&1 | tee "$run/run.log"
cat "$run/SUMMARY.txt"
