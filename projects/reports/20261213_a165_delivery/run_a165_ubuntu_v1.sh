#!/usr/bin/env bash
set -euo pipefail
base=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
pin=540bfeeeda8595b5708f6f1c8e7d84f303d12c1b
gpu=${A165_GPU:-1}
output=${A165_OUTPUT:-/data0/lzy/ZAPS-results/diag_a165_sr_split_alpha}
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
git apply --whitespace=nowarn - <<'A165_PATCH'
--- a/projects/utils/a164_alpha_diag.py
+++ b/projects/utils/a164_alpha_diag.py
@@ -10,7 +10,7 @@
 CURVATURE_FLOOR = 1e-24
 
 
-def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
+def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response, fit_parity=None):
     import torch
 
     assert_devices(zaps.device, clean=clean, native_direction=q, residual=residual,
@@ -63,7 +63,16 @@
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
+        full_error = _observed_tensor(error if fit is None else error * fit, clean_response, op)
         image_gradient = op.transpose(full_error.to(clean_response.dtype)) / scale
         counts['module_adjoint_actions'] += 1
         counts['module_dwt_analysis'] += 1
@@ -96,7 +105,8 @@
         # H is linear. Evaluating H(W^T v / sqrt(alpha_bar)) directly avoids secant cancellation.
         point['curvature_H'] = 1
         response = _informative(op.H(synthesize(direction) / scale), op).double()
-        curvature = _dot(response, response)
+        fit_response = response if fit is None else response[fit]
+        curvature = _dot(fit_response, fit_response)
         point['curvature'] = curvature
         if not math.isfinite(curvature):
             return fallback('NONFINITE_CURVATURE')
@@ -131,6 +141,12 @@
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
--- a/projects/utils/diag_a162_anchored_subband.py
+++ b/projects/utils/diag_a162_anchored_subband.py
@@ -254,18 +254,21 @@
     summarize_panel(root, status, rows, config, title='A162', candidate='subband', screen_cell=screen)
 
 
-def summarize_panel(root, status, rows, config, *, title, candidate, screen_cell, trace_summary=None):
-    arms = ('scalar', 'K1', candidate)
+def summarize_panel(root, status, rows, config, *, title, candidate, screen_cell, trace_summary=None,
+                    control="K1", cells=None):
+    arms = ('scalar', control, candidate)
+    cells = PRESETS[PRESET] if cells is None else cells
+    planned = len(cells) * len(IMAGES)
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
@@ -273,20 +276,20 @@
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
@@ -336,7 +339,7 @@
     report['quality_screen'] = ('incomplete' if status['status'] != 'complete' else
                                 'candidate' if all(
                                     report['groups'].get(task, {}).get('verdict') == 'candidate'
-                                    for _, task in PRESETS[PRESET]) else 'joint_screen_not_met')
+                                    for _, task in cells) else 'joint_screen_not_met')
     lines.append('Offline gates H / Ht / Resizer forwards / physical VJP attempts / completed')
     for stage, ledger in offline.items():
         lines.append(f'  {stage}: ' + ' / '.join(str(ledger[key]) for key in depth.OFFLINE_COUNTS))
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
+CARD = a162.PROJECTS/'experiment_cards/A165_sr_split_observation_alpha_v1.md'
 REFERENCE = a162.REFERENCE
 REFERENCE_SHA256 = 'fc7913075b1e40ec13eb1413c9a05a5975adfa5d1eac5110c297b825d18e6e2f'
-CONTROLS = dict(arms=list(ARMS), variable='diagonal_multiplier_alpha',
+CONTROLS = dict(arms=list(ARMS), variable='checkerboard_split_alpha',
                 normalization='max_abs_c_clamped_1e-12',
                 line_search='exact_FP64_linear_operator_response',
                 curvature_floor=method.CURVATURE_FLOOR,
@@ -37,7 +38,18 @@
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
+    return cells
 
 
 class AlphaDiagCase(runtime.PresetCase):
@@ -47,10 +59,21 @@
         self.arms = ARMS[offset:] + ARMS[:offset]
 
     def response_update(self, arm):
-        return method.update if arm == 'alpha_k1' else None
+        if arm != 'split_alpha_k1':
+            return method.update if arm == 'alpha_k1' else None
+        step = 0
+        def split(*args, **kwargs):
+            nonlocal step
+            result = method.update(*args, **kwargs, fit_parity=step % 2)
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
@@ -58,7 +81,9 @@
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
@@ -94,56 +119,32 @@
 
 def finish_case(root, cell, row, adapter):
     a162.finish_case(root, cell, row, adapter, arms=ARMS)
+    require(all(item['passed'] for item in row['historical_replay'].values()), 'A164 scalar/alpha replay differs')
 
 
 def verify_budget(rows, total):
-    a162.verify_panel_budget(rows, total, PHASES, 'A164')
+    require(tuple(row['case']['image_id'] for row in rows) == IMAGES and
+            all(row['case']['task'] == 'super_resolution' for row in rows) and
+            total['forwards'] == total['forward_attempts'] == 3600 and
+            total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == 120 and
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
@@ -155,5 +156,5 @@
 
 
 def summarize(root, status, rows, config):
-    a162.summarize_panel(root, status, rows, config, title='A164', candidate='alpha_k1',
-                        screen_cell=screen, trace_summary=trace_summary)
+    a162.summarize_panel(root, status, rows, config, title='A165', candidate='split_alpha_k1',
+                        screen_cell=screen, trace_summary=trace_summary, control="alpha_k1", cells=PRESETS[PRESET])
--- a/projects/utils/diag_a161_paper_table_completion.py
+++ b/projects/utils/diag_a161_paper_table_completion.py
@@ -434,7 +434,7 @@
             allowed = ('preflight_passed',) if paired else ('preflight_passed','complete')
             rules.require(gates.get('preflight')=='passed' and previous['status'] in allowed,
                           'Preflight or previous production failed. Preserve it and choose a new run ID.')
-        journal = dict(experiment={'anchored-subband': 'A162', 'sign-projection': 'A163', 'alpha-diag': 'A164'}.get(stage_dir, 'A161'),
+        journal = dict(experiment={'anchored-subband': 'A162', 'sign-projection': 'A163', 'alpha-diag': 'A165'}.get(stage_dir, 'A161'),
                        stage=args.stage, phase=args.phase,
                        started=time_utc(), status='running')
         execution = dict(rows=[], failed_row=None, operation='setup', active_case=None)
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
--- /dev/null
+++ b/projects/experiment_cards/A165_sr_split_observation_alpha_v1.md
@@ -0,0 +1,30 @@
+# A165 · ImageNet 四倍超分的分区验证对角
+
+日期 2026-12-13 · 版本 v1 · 负责人 测测 · 来源 实验方案 · 待独立初评与方向审核
+
+## 假设与父记录
+
+A164 三臂已完成。超分 α-K1 相比标量 −0.021917 dB，0/10 胜，普通 K1 −0.484599 dB。α-K1 当步通过代理下降门控仍不能保证终局获益。此前 A161 更深迭代恶化，A162 尝试尺度分组，A163 尝试符号投影。本轮检验同一步拟合出的各向异性更新能否在另一组观测坐标上也降低误差。
+[固定父归档](https://github.com/lzy75/ZAPS/blob/35e0f9176cc1c6050806b23c245d9def4765c8df/synced_results/diag_a164_alpha_diag_k1/20261213T120743Z-oJrNZmro/summary.json)
+
+## 唯一因素与候选
+
+只替换 **α-K1 对角细化的观测拟合与验收协议**。保留原标量锚点、全量 ω、db4 支撑、电噪声实现、物理 H/Ht、A164 桥接和更新窗口。不引入模型前向或待调倍率。
+
+1. 按低分辨率像素行列奇偶的棋盘格等分观测位置。同一位置的 RGB 同组。以末轮步序奇偶交换拟合集和核验集，避免固定一组位置总被用于选方向。
+2. 从全观测闭式标量锚点出发，仅用拟合集 A 的残差构造 A164 的系数预条件方向，沿该方向以 A 的响应做解析线搜索。保持原系数支撑。
+3. 用核验集 B 比较实际合成的候选和原标量，要求同一冻结目标下 B 严格下降，同时通过 A164 原全观测下降门控。任一未通过则回到精确标量。每步记录 A/B/全量损失、接受原因、相对位移和所有算子调用。网络预测和标量已使用完整观测，因此 B 只用于检验增量的跨坐标一致性，不能当独立噪声样本、独立图像或无偏风险估计。
+
+## 验证与判据
+
+- CPU 合成检查分区覆盖、伴随、解析步和实际合成验收、桥接和调用账本。验证一个只降低 A 损失但恶化 B 的构造例会回退；实际机器门控失败即停。
+- 第一轮只跑 A164 已用 ImageNet 00000–00009 的 SR4、σ=.05，三臂为原标量、原 α-K1、新 α-K1。共用 270F/9B 前缀，各臂 30F/1B 后缀，每方法等效 300F/10B，三臂十图实计 3600F/120B；无 UNet 输入 VJP/JVP，物理 Resizer 转置及其 VJP 另计。复用 A164 相同观测哈希、模型、种子和时间网格。候选预期与 α-K1 同阶算子成本，分区残差切片和切换不增加候选 H/Ht 调用上限，实测全程与等效时钟分别报告。以 A164 两任务总时钟约 25 分钟作排队参考，先核对 SR 单项时钟再估本轮 ETA。
+- 两个原臂须复现 A164 的配对指标和预算，按原卡容差执行。GT 只用于离线指标。新目录写运行身份、逐图指标及逐位置 trace，旧结果保持原位。
+- 开发通过预设为新臂相比标量平均 PSNR ≥ +0.10 dB，至少 8/10 严格胜出，均值 SSIM 不降、LPIPS 不升，并报告最差图和配对时钟。新臂也报告较 α-K1 的差值。LPIPS 轻微例外可以描述，但保留原门槛结果。
+- 开发通过后，冻结所有参数，在历史未用于筛选的十图上另卡复验。只有独立复验通过才表述为该协议下对角稳定优于标量。若回退占多数且 PSNR 不达标，停用分区规则；若接受较多却仍退化，则跨坐标一致性不足以预测终局收益，停止扩大该方向。中间结果列为探索，保留全量负例。本卡在中期正文新结果截止之后。
+
+## 评审记录
+
+- 测测独立初评：待完成。
+- 鞭鞭方向审核：待完成。
+- 实现、Ubuntu 命令及 GPU 执行：未启动。
A165_PATCH
git add -- projects
git -c user.name='ZAPS A165' -c user.email='zaps-a165@example.invalid' commit -qm 'A165 checkerboard observation validation'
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
printf 'A165 results: %s\n' "$run"
CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" alpha-diag preflight "${args[@]}" 2>&1 | tee "$run/preflight.log"
CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" alpha-diag run "${args[@]}" --gpu "$gpu" 2>&1 | tee "$run/run.log"
cat "$run/SUMMARY.txt"
