"""Bind a run to its P0 seal and fail before opening any paid sampler."""
from .plan import METRICS, require

RNG = ('entry_cpu_rng','entry_cuda_rng','initial_noise','final_cpu_rng','final_cuda_rng')


def sibling(root, batch):
    return root.parent/(root.parent.name+'-'+batch)


def reject_late_center(root):
    # Never convert an independent panel to a combined run, even after a crash.
    for b in ('P2','P3'):
        path = sibling(root, b)
        require(not path.exists(), 'Start a new run for P0 after independent '+b)


def parent(root, batch, pin):
    from .records import read
    from .sync import verified
    if batch not in ('P2','P3'):
        return None
    p0 = sibling(root,'P0')
    if not p0.exists():
        require(not p0.is_symlink() and not (root.parent/'.linked').exists(),
                'Missing P0 for combined run')
        return None
    require(not p0.is_symlink() and (p0/'publish').is_dir(), 'Unsealed or invalid P0')
    manifest = verified(p0, 'P0', pin)
    pub = p0/'publish'
    seal = dict(mode='linked', parent=p0.name, manifest=manifest['manifest.json'],
                records=manifest['records.json'], csv=manifest['paired_per_image.csv'])
    return seal, read(pub/'resolved_config.json'), read(pub/'records.json')


def mode(link):
    return link[0] if link else dict(mode='standalone')


def compatible(config, cases, link):
    if not link:
        return
    _, baseline, _ = link
    for k in ('card_sha256','manifest_sha256','model_library','kernel','metrics',
              'versions','device','precision','code'):
        require(config[k] == baseline[k], 'P0 protocol differs: '+k)
    for field in ('blur_policy_sha256', 'history_sha256'):
        require(config.get(field) == baseline.get(field), 'P0 protocol differs: '+field)
    for c in cases:
        dataset, image, _, group = keys(c)
        require(config['checkpoints'][dataset] == baseline['checkpoints'][dataset],
                'P0 weights differ')
        require(baseline['assets'][image] == config['assets'][image] and
                baseline['controllers'][group] == config['controllers'][c['cell']],
                'P0 image or operator differs: '+image)


def keys(c):
    dataset = c['dataset']
    group = dataset+'_zaps_'+c['task']+'_n050'
    return dataset, dataset+'_'+c['image_id'], group+'_'+c['image_id'], group


def measurement(c, obs, prior):
    key = c['key']
    require(prior['standard_noise'] == obs['standard_noise'], 'Noise comparison drift: '+key)
    if c['batch'] == 'P2':
        require(prior['y']['sha256'] != obs['y']['sha256'], 'Reused y across true sigmas')
    else:
        require(all(prior.get(k) == obs.get(k) for k in ('y','mask','measurement_protocol',
                'generation_device','truth_sha256','kernel_sha256')),
                f"P0/P3 observation drift: {key} expected={prior['y']} actual={obs['y']}")


def paired(row, ref):
    c, base = row['case'], ref['case']
    key = base['key']
    obs, reference = row['observation'], ref['observation']
    require(all(base[k] == c[k] for k in ('image_id','image_sha256','seed','measurement_seed',
                                          'mask_seed','kernel_seed','dataset','task','host',
                                          'measurement_protocol'))
            and reference['standard_noise'] == obs['standard_noise'], 'Noise comparison drift: '+key)
    require(all(row['pairing'][k] == ref['pairing'][k] for k in RNG),
            'Initial state or RNG drift: '+key)
    measurement(c, obs, reference)
    if c['batch'] == 'P2':
        return
    error = max(abs(row['arms'][a][m]-ref['arms'][a][m]) for a in ('K0','K1') for m in METRICS)
    require(error <= 2e-5, 'P0/P3 shared control metric differs: '+key)
    return error


def compare(row, link, existing):
    c = row['case']
    if link:
        paired(row, link[2][keys(c)[2]])
    if c['batch'] == 'P2':
        other = (c['task'], c['image_id'])
        if other in existing:
            paired(row, existing[other])
        existing[other] = row


def evidence(root, config, rows):
    batch = rows[0]['case']['batch']
    if batch not in ('P2','P3'):
        return None
    link = parent(root, batch, config['code']['commit'])
    require(config['dependency'] == mode(link), 'P0 seal or standalone mode changed')
    if not link:
        return dict(status='standalone', reason='No P0 in this independent run')
    compatible(config, [r['case'] for r in rows], link)
    seal, _, records = link
    pointers, errors = {}, {}
    for row in rows:
        c = row['case']
        key = keys(c)[2]
        value = paired(row, records[key])
        if value is not None:
            errors[key] = value
        pointers[c['key']] = 'paired_per_image.csv#key='+key
    return dict(status='verified', source='synced_results/diag_a173_thesis20/'+seal['parent'],
                local_records_sha256=seal['records'], csv_sha256=seal['csv'], parent_manifest=seal['manifest'],
                pointers=pointers, max_abs_metric_error=errors)
