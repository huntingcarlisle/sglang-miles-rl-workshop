"""Resolve a lab-container profile; runtime device assignment is an external precondition."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

UUID = re.compile(r'(?:GPU-)?([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\Z')
QUERY = ['nvidia-smi', '--query-gpu=index,uuid,name,mig.mode.current', '--format=csv,noheader,nounits']
MASK_KEYS = ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
             'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')


class ProfileError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ProfileError(message)


def gpu_uuid(value):
    require(isinstance(value, str), 'GPU UUID must be text')
    match = UUID.fullmatch(value)
    require(match is not None, 'Require a complete physical GPU UUID; MIG and abbreviated IDs are unsupported')
    return 'GPU-' + match.group(1).lower()


def uuid_list(value, label):
    require(isinstance(value, str) and value != '', label + ' must be a nonempty UUID list')
    values = [gpu_uuid(item.strip()) for item in value.split(',')]
    require(len(set(values)) == len(values), label + ' contains duplicate GPU IDs')
    return values


def devices_checked(devices):
    require(type(devices) is list and len(devices) in (1, 2), 'Exactly one or two visible H100 devices are required')
    result = []
    for item in devices:
        require(type(item) is dict and set(item) == {'index', 'uuid', 'name'}, 'Malformed visible device record')
        require(type(item['index']) is int and item['index'] >= 0, 'Device index must be a nonnegative integer')
        require(isinstance(item['name'], str) and re.fullmatch(r'NVIDIA H100(?: [A-Za-z0-9 ._-]+)?', item['name']) is not None,
                'Only NVIDIA H100 device names are supported')
        result.append({'index': item['index'], 'uuid': gpu_uuid(item['uuid']), 'name': item['name']})
    require(len({d['index'] for d in result}) == len(result), 'Duplicate device indices')
    require(len({d['uuid'] for d in result}) == len(result), 'Duplicate GPU UUIDs')
    return result


def from_preflight(data):
    """Read a supplied historical preflight receipt, not live auto-detection."""
    require(type(data) is dict, 'Preflight inventory must be an object')
    try:
        rows = data['gpu_inventory']
        require(type(rows) is list and type(data['gpu_count']) is int and data['gpu_count'] == len(rows),
                'Preflight count and population differ')
        for row in rows:
            require(type(row) is dict and set(row) == {'index', 'uuid', 'name', 'total_memory_bytes', 'capability'}, 'Malformed preflight GPU row')
            require(type(row['total_memory_bytes']) is int and row['total_memory_bytes'] > 0, 'Missing physical memory observation')
            require(row['capability'] == [9, 0] and all(type(x) is int for x in row['capability']), 'Unexpected H100 CUDA capability')
        devices = devices_checked([{k: row[k] for k in ('index', 'uuid', 'name')} for row in rows])
        require({row['index'] for row in devices} == set(range(len(devices))), 'Preflight CUDA indices are not contiguous')
        devices.sort(key=lambda row: row['index'])
        driver_rows = data['driver_inventory']
        require(type(driver_rows) is list and len(driver_rows) == len(devices), 'Driver and CUDA inventory counts differ')
        driver_ids, indices = [], []
        for row in driver_rows:
            require(isinstance(row, str), 'Driver row must be text')
            columns = next(csv.reader([row], skipinitialspace=True))
            require(len(columns) == 3 and re.fullmatch(r'0|[1-9][0-9]*', columns[0]) is not None, 'Malformed driver inventory')
            require(re.fullmatch(r'[0-9]+(?:\.[0-9]+)+', columns[2]) is not None, 'Malformed driver version')
            indices.append(int(columns[0]));driver_ids.append(gpu_uuid(columns[1]))
        require(len(set(indices)) == len(indices) and len(set(driver_ids)) == len(driver_ids), 'Duplicate driver inventory IDs')
        require(set(driver_ids) == {row['uuid'] for row in devices}, 'Driver and CUDA GPU identities differ')
        return {'source_kind': 'supplied-preflight-file', 'devices': devices,
                'nvml_inventory': [{'index': index, 'uuid': identity} for index, identity in zip(indices, driver_ids)],
                'observed_cuda_uuid_order': [row['uuid'] for row in devices],
                'mig_observation': 'not recorded; physical CUDA/driver UUID sets agree'}
    except (KeyError, TypeError, csv.Error) as error:
        raise ProfileError('Malformed preflight inventory: ' + str(error)) from error


def from_nvidia_smi(output):
    require(isinstance(output, str) and output.strip(), 'Empty nvidia-smi inventory')
    rows = []
    try:
        for columns in csv.reader(output.splitlines(), skipinitialspace=True):
            require(len(columns) == 4, 'Expected index, UUID, name and MIG mode')
            index, identity, name, mig = [value.strip() for value in columns]
            require(re.fullmatch(r'0|[1-9][0-9]*', index) is not None, 'Malformed nvidia-smi index')
            require(mig == 'Disabled', 'Live auto-detection requires explicitly disabled MIG')
            rows.append({'index': int(index), 'uuid': identity, 'name': name})
    except csv.Error as error:
        raise ProfileError('Malformed nvidia-smi CSV') from error
    devices = devices_checked(rows)
    return {'source_kind': 'live-nvidia-smi', 'devices': devices,
            'nvml_inventory': [{'index': row['index'], 'uuid': row['uuid']} for row in devices],
            'observed_cuda_uuid_order': None, 'mig_observation': 'Disabled'}


def resolve(inventory, override=None, masks=None, assigned_uuids=None):
    require(type(inventory) is dict and set(inventory) == {'source_kind', 'devices', 'nvml_inventory', 'observed_cuda_uuid_order', 'mig_observation'}, 'Malformed normalized inventory')
    require(inventory['source_kind'] in ('supplied-preflight-file', 'live-nvidia-smi'), 'Unknown inventory origin')
    require(isinstance(inventory['mig_observation'], str), 'Malformed MIG observation')
    if inventory['source_kind'] == 'live-nvidia-smi':
        require(inventory['mig_observation'] == 'Disabled', 'Live inventory must establish disabled MIG')
    devices = devices_checked(inventory['devices']);visible = [row['uuid'] for row in devices]
    nvml = inventory['nvml_inventory']
    require(type(nvml) is list and len(nvml) == len(devices), 'Malformed NVML population')
    for row in nvml:
        require(type(row) is dict and set(row) == {'index', 'uuid'} and type(row['index']) is int and row['index'] >= 0,
                'Malformed NVML row')
        require(gpu_uuid(row['uuid']) == row['uuid'], 'NVML UUID is not canonical')
    require(len({row['index'] for row in nvml}) == len(nvml) and {row['uuid'] for row in nvml} == set(visible),
            'NVML index/UUID population differs')
    observed_cuda = inventory['observed_cuda_uuid_order']
    if inventory['source_kind'] == 'supplied-preflight-file':
        require(type(observed_cuda) is list and observed_cuda == [row['uuid'] for row in sorted(devices, key=lambda row: row['index'])],
                'Historical CUDA order differs from explicit CUDA indices')
    else:
        require(observed_cuda is None, 'NVML enumeration cannot establish observed CUDA order')
    require(masks is None or type(masks) is dict, 'Masks must be a mapping')
    masks = {} if masks is None else dict(masks)
    require(set(masks) <= set(MASK_KEYS), 'Unknown mask input')
    require(all(isinstance(value, str) for value in masks.values()), 'Mask values must be strings')
    for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL'):
        require(key not in masks, 'Unsupported process mask: ' + key)
    # CUDA Programming Guide sections 5.2.1.1-2: enumeration settings do not
    # establish an observed ordinal-to-UUID mapping. Keep requests separate.
    requested_device_order = masks.get('CUDA_DEVICE_ORDER')
    if requested_device_order is not None:
        require(requested_device_order in ('FASTEST_FIRST', 'PCI_BUS_ID'), 'Unsupported explicit CUDA device ordering')
    requested_cuda_order = None
    requested_cuda_ordinals = None
    if 'CUDA_VISIBLE_DEVICES' in masks:
        value = masks['CUDA_VISIBLE_DEVICES']
        if re.fullmatch(r'(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*', value):
            requested_cuda_ordinals = [int(item) for item in value.split(',')]
            require(len(requested_cuda_ordinals) == len(visible) and set(requested_cuda_ordinals) == set(range(len(visible))),
                    'Numeric CUDA mask must be a complete unique permutation of 0..N-1')
        else:
            require(all(item.strip().startswith('GPU-') for item in value.split(',')),
                    'CUDA mask must be a complete ordinal permutation or complete GPU UUID list')
            requested_cuda_order = uuid_list(value, 'CUDA_VISIBLE_DEVICES')
            require(set(requested_cuda_order) == set(visible), 'CUDA mask narrows or differs from NVML visibility; no profile selected')
    nvidia_check = 'not supplied'
    if 'NVIDIA_VISIBLE_DEVICES' in masks:
        value = masks['NVIDIA_VISIBLE_DEVICES']
        if value == 'all':
            nvidia_check = 'runtime all; external platform assignment remains a precondition'
        elif value == 'void':
            require(inventory['source_kind'] == 'live-nvidia-smi',
                    'Runtime void metadata requires a live physical inventory')
            nvidia_check = 'runtime void sentinel; no device identity or assignment attested; CUDA proof remains required'
        elif all(re.fullmatch(r'0|[1-9][0-9]*', part.strip()) is not None for part in value.split(',')):
            ids = [int(part.strip()) for part in value.split(',')]
            require(len(ids) == len(visible) and len(set(ids)) == len(ids), 'NVIDIA runtime ordinal count differs or is duplicated')
            nvidia_check = 'runtime ordinal count only; ordinal identity is not inferred'
        else:
            ids = uuid_list(value, 'NVIDIA_VISIBLE_DEVICES')
            require(set(ids) == set(visible), 'NVIDIA runtime UUID metadata differs from visible devices')
            nvidia_check = 'exact runtime UUID set'
    assignment_check = 'not supplied; Docker/DLI assignment is an external deployment precondition'
    if assigned_uuids is not None:
        ids = uuid_list(assigned_uuids, 'optional assigned UUIDs')
        require(set(ids) == set(visible), 'Optional assigned UUID contract differs from visible devices')
        assignment_check = 'exact optional UUID set; caller provenance is external'
    require(override is None or (type(override) is str and override in ('auto', '1', '2')), 'WORKSHOP_GPUS must be unset, auto, 1 or 2')
    mode = 'auto' if override in (None, 'auto') else 'explicit'
    if mode == 'explicit':
        require(int(override) == len(visible), 'WORKSHOP_GPUS differs from actual visibility; override does not mask devices')
    return {'schema_version': 1, 'kind': 'workshop-gpu-profile-selection', 'gpus': len(visible), 'mode': mode,
            'inventory': inventory, 'nvml_inventory_uuid_order': [row['uuid'] for row in nvml],
            'requested_cuda_uuid_order': requested_cuda_order, 'requested_cuda_ordinal_order': requested_cuda_ordinals,
            'requested_cuda_device_order': requested_device_order,
            'cuda_device_order_policy': requested_device_order or 'FASTEST_FIRST',
            'cuda_device_order_policy_source': 'explicit environment' if requested_device_order else 'CUDA documented default',
            'observed_cuda_uuid_order': observed_cuda,
            'observed_cuda_order_scope': 'historical supplied preflight only' if observed_cuda is not None else 'not observed',
            'checked_masks': masks,
            'nvidia_metadata_check': nvidia_check, 'assignment_crosscheck': assignment_check,
            'platform_assignment_verified': False, 'visibility_changed': False,
            'environment_updates': {'WORKSHOP_GPUS': str(len(visible))},
            'scope': 'Profile resolution only; actual CUDA/kernel/terminal inheritance and DLI assignment remain separately verified'}


def read_json(path):
    def pairs(rows):
        value = {}
        for key, item in rows:
            require(key not in value, 'Duplicate JSON field: ' + key);value[key] = item
        return value
    return json.loads(path.read_text(), object_pairs_hook=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory-file', type=Path, help='Supplied retained preflight fixture; never labeled live detection')
    parser.add_argument('--assigned-uuids', help='Optional stronger externally supplied assignment crosscheck')
    parser.add_argument('--format', choices=('json', 'count'), default='json')
    args = parser.parse_args(argv)
    try:
        if args.inventory_file is not None:
            inventory = from_preflight(read_json(args.inventory_file))
        else:
            require(os.environ.get('WORKSHOP_DEDICATED_CONTAINER') == '1', 'Live selector is only for the existing dedicated lab-container entrypoint; no host inventory selection')
            result = subprocess.run(QUERY, check=True, capture_output=True, text=True, timeout=15)
            inventory = from_nvidia_smi(result.stdout)
        report = resolve(inventory, os.environ.get('WORKSHOP_GPUS'),
                         {key: os.environ[key] for key in MASK_KEYS if key in os.environ}, args.assigned_uuids)
        if args.inventory_file is not None:
            report['input_file_sha256'] = hashlib.sha256(args.inventory_file.read_bytes()).hexdigest()
        print(report['gpus'] if args.format == 'count' else json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (ProfileError, OSError, ValueError, subprocess.SubprocessError) as error:
        print('GPU profile rejected: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
