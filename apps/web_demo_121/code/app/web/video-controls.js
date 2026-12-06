const $ = id => document.getElementById(id);

const groups = {
    sampling: ['frame_interval', 'range_start', 'range_end'],
    glob: ['window_size', 'num_points', 'tracking_conf', 'loop_closure', 'loop_conf', 'ba', 'depth_refine'],
    colmap: ['colmap_matcher', 'colmap_overlap', 'colmap_max_image_size'],
    da3: ['da3_resolution', 'da3_window', 'da3_confidence_percentile'],
};

const stages = {
    video: 'Sampling frames',
    glob3r: 'Glob3R poses',
    colmap: 'COLMAP poses',
    da3: 'DA3 depth',
    normalize: 'Aligning geometry',
    boxfusion: 'BoxFusion',
    viewer: 'Building previews',
};

function makeFields(parent, fields, names) {
    for (const name of names) {
        const field = fields[name];
        const wrapper = document.createElement('label');
        const label = document.createElement('span');
        label.textContent = field.label;
        const control = document.createElement(field.choices ? 'select' : 'input');
        control.id = 'video-' + name;
        control.name = name;
        if (field.choices) {
            for (const [value, text] of Object.entries(field.choices)) control.append(new Option(text, value));
        } else if (typeof field.default === 'boolean') {
            control.type = 'checkbox';
        } else {
            control.type = 'number';
            control.required = true;
            Object.assign(control, {min: field.min, max: field.max, step: field.step});
        }
        wrapper.append(label, control);
        parent.append(wrapper);
    }
}

export function installVideoControls({catalog, limit, api, watch}) {
    const dialog = $('videoDialog');
    const route = $('videoRoute');
    const mode = $('videoMode');
    const error = $('videoFormError');
    const controls = {...catalog.fields, ...catalog.boxfusion};
    let source = null;
    let state = null;

    let probe = null;
    for (const [value, text] of Object.entries(catalog.routes)) route.append(new Option(text, value));
    for (const [group, names] of Object.entries(groups)) if (group !== 'sampling') makeFields($(group + 'Fields'), catalog.fields, names);
    makeFields($('boxFields'), catalog.boxfusion, Object.keys(catalog.boxfusion));

    function enabled(name, visible) {
        const control = $('video-' + name);
        control.disabled = !visible;
        control.parentElement.hidden = !visible;
    }

    function refreshForm() {
        const pose = mode.value === 'full';
        const glob = pose && route.value.startsWith('glob3r');
        const colmap = pose && route.value === 'colmap_da3';
        $('videoRouteField').hidden = !pose;
        $('samplingOptions').hidden = true;
        $('rangeOptions').hidden = !pose || !probe;
        $('globOptions').hidden = !glob;
        $('colmapOptions').hidden = !colmap;
        $('da3Options').hidden = !pose || !route.value.endsWith('_da3');
        for (const [group, names] of Object.entries(groups)) {
            if (group === 'sampling') continue;
            for (const name of names) enabled(name, !$(group + 'Options').hidden);
        }
        enabled('depth_refine', glob && route.value === 'glob3r_refine' && $('video-ba').value !== 'off');
        enabled('loop_conf', glob && $('video-loop_closure').checked);
        enabled('colmap_overlap', colmap && $('video-colmap_matcher').value !== 'exhaustive');
        enabled('fusion_iterations', $('video-fusion_enabled').checked);
        $('runVideo').textContent = !probe && !source ? 'Upload and count frames' : (pose ? 'Run reconstruction' : 'Run BoxFusion');
    }

    function selectedFrames() {
        if (!probe) return 0;
        const interval = Math.max(1, $('videoInterval').valueAsNumber || 1);
        const start = Math.max(0, $('videoStart').valueAsNumber || 0);
        const end = $('videoEnd').valueAsNumber || probe.duration_seconds;
        const first = Math.max(0, Math.min(probe.frame_count - 1, Math.round(start * probe.fps)));
        const last = Math.max(first + 1, Math.min(probe.frame_count, Math.round(end * probe.fps)));
        return Math.ceil((last - first) / interval);
    }

    function showProbe(value) {
        probe = value;
        const seconds = value.duration_seconds;
        $('videoProbe').textContent = value.frame_count.toLocaleString() + ' frames · ' + value.fps.toFixed(2) + ' fps · ' + seconds.toFixed(1) + ' s';
        $('videoStart').max = seconds;
        $('videoEnd').max = seconds;
        $('videoEnd').value = seconds.toFixed(1);
        $('videoStart').value = '0';
        $('videoInterval').value = String(Math.max(1, Math.round(value.frame_count / 125)));
        refreshCount();
        refreshForm();
    }

    function refreshCount() {
        if (!probe) return;
        const count = selectedFrames();
        const note = count > 180 ? ' The video worker still rejects more than 180 frames until that service is updated.' : '';
        const problem = count < 6 ? ' Select at least 6 frames.' : (count > 1800 ? ' Select at most 1800 frames.' : '');
        $('videoSampleCount').textContent = count.toLocaleString() + ' frames will be reconstructed.' + problem + note;
    }

    function open(previous) {
        $('videoForm').reset();
        source = previous;
        probe = previous?.video_probe || null;
        const settings = source?.video_options || catalog.defaults;
        $('videoFileField').hidden = !!source;
        $('videoFile').required = !source;
        $('videoModeField').hidden = !source?.pipeline?.geometry_ready;
        $('videoDialogTitle').textContent = source ? 'Re-run video' : 'Video reconstruction';
        route.value = settings.route;
        mode.value = 'full';
        for (const [key, field] of Object.entries(controls)) {
            const control = $('video-' + key);
            if (!control) continue;
            const value = (settings[key] ?? settings.boxfusion?.[key]) ?? field.default;
            if (control.type === 'checkbox') control.checked = value;
            else control.value = value;
        }
        error.textContent = '';
        if (probe) showProbe(probe);
        else {$('videoProbe').textContent = ''; $('videoSampleCount').textContent = '';}
        refreshForm();
        dialog.showModal();
    }

    function collect(fields) {
        const settings = {};
        for (const key of Object.keys(fields)) {
            const control = $('video-' + key);
            if (!control || control.disabled) continue;
            settings[key] = control.type === 'checkbox' ? control.checked
                : control.type === 'number' ? control.valueAsNumber : control.value;
        }
        return settings;
    }

    for (const id of ['videoInterval', 'videoStart', 'videoEnd']) $(id).oninput = refreshCount;
    $('uploadVideoButton').hidden = false;
    $('uploadVideoButton').onclick = () => open(null);
    $('rerunVideoButton').onclick = () => state && open(state);
    $('dismissVideoDialog').onclick = () => dialog.close();
    $('videoForm').onchange = refreshForm;
    $('videoForm').onsubmit = async event => {
        event.preventDefault();
        error.textContent = '';
        $('runVideo').disabled = true;
        try {
            const options = {route: route.value, ...collect(catalog.fields), boxfusion: collect(catalog.boxfusion),
                frame_interval: $('videoInterval').valueAsNumber, range_start: $('videoStart').valueAsNumber,
                range_end: $('videoEnd').valueAsNumber};
            if (!probe && !source) {
                const file = $('videoFile').files[0];
                if (!file) throw Error('Choose a video.');
                if (file.size > limit) throw Error('Videos must be ' + limit / (1024 ** 2) + ' MB or smaller.');
                $('runVideo').textContent = 'Counting frames…';
                const response = await fetch('api/upload/video', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/octet-stream', 'X-File-Name': encodeURIComponent(file.name)},
                    body: file,
                });
                const result = await response.json();
                if (!response.ok) throw Error(result.detail || response.statusText);
                source = {id: result.id, stage: 'choose_sampling', video_probe: result.probe};
                showProbe(result.probe);
                watch(result.id);
                return;
            }
            const result = await api('api/jobs/' + source.id + '/video', {mode: mode.value, options});
            dialog.close();
            watch(result.id);
        } catch (problem) {
            error.textContent = problem.message;
        } finally {
            $('runVideo').disabled = false;
        }
    };

    return {
        status(next) {
            const isVideo = next.input_kind === 'video';
            state = isVideo ? next : null;
            $('rerunVideoButton').hidden = !isVideo;
            const list = $('videoStages');
            const completed = next.pipeline?.stages || [];
            const active = next.stage === 'video_pipeline' ? next.pipeline?.stage : null;
            const entries = completed.map(item => {
                const label = stages[item.stage] || item.stage;
                return [label + (item.elapsed_seconds == null ? '' : ' · ' + item.elapsed_seconds.toFixed(1) + ' s'),
                    item.returncode ? 'failed' : 'complete'];
            });
            if (active && !completed.some(item => item.stage === active)) entries.push([stages[active] || active, 'running']);
            list.hidden = !isVideo || !entries.length;
            list.replaceChildren(...entries.map(([text, kind]) => {
                const node = document.createElement('li');
                node.textContent = text;
                node.className = kind;
                return node;
            }));
        },
        summarize(scene) {
            const options = scene.options;
            const quality = scene.quality || {};
            const importedSourceNames = {'capture_rgbd': 'Registered RGB-D', 'lingbot_map2': 'LingBot-Map 2'};
            const routeName = importedSourceNames[scene.depth_source]
                || catalog.routes[options?.route] || 'Glob3R + Depth Refine';
            const segments = [routeName, (quality.registered_frames ?? scene.views.length) + ' registered views',
                scene.point_count.toLocaleString() + ' points', scene.boxes.objects.length + ' boxes'];
            if (quality.sampled_frames) segments.push(quality.sampled_frames + ' sampled frames');
            if (quality.mean_valid_depth_fraction != null) segments.push(
                Math.round(100 * quality.mean_valid_depth_fraction) + '% valid depth');
            const confidence = quality.da3_confidence_filter;
            if (confidence?.enabled) {
                const coverage = [confidence.valid_fraction_before, confidence.valid_fraction_after]
                    .map(value => (100 * value).toFixed(1) + '%').join(' → ');
                segments.push('DA3 coverage ' + coverage);
            }
            const errorPx = quality.bundle_adjustment_reprojection_px?.median ?? quality.colmap_mean_reprojection_error_px;
            if (errorPx != null) segments.push(errorPx.toFixed(2) + ' px reprojection error');
            const detectedFrames = scene.detector?.stats?.detection_frame_ids?.length;
            if (detectedFrames) segments.push(detectedFrames + ' BoxFusion detection frames');
            $('videoQuality').textContent = segments.join(' · ');
            const list = $('appliedParameters');
            list.replaceChildren();
            list.parentElement.hidden = !options;
            if (!options) return;
            const selectedGroups = [...groups.sampling,
                ...(options.route === 'colmap_da3' ? groups.colmap : groups.glob),
                ...(options.route.endsWith('_da3') ? groups.da3 : [])];
            for (const [key, value] of Object.entries({...options, ...options.boxfusion})) {
                if ((!selectedGroups.includes(key) && !(key in catalog.boxfusion))
                    || (key === 'depth_refine' && (options.route !== 'glob3r_refine' || options.ba === 'off'))
                    || (key === 'loop_conf' && !options.loop_closure)
                    || (key === 'colmap_overlap' && options.colmap_matcher === 'exhaustive')
                    || (key === 'fusion_iterations' && !options.boxfusion.fusion_enabled)) continue;
                const label = document.createElement('dt');
                const text = document.createElement('dd');
                label.textContent = controls[key].label;
                text.textContent = controls[key].choices?.[value] ?? (typeof value === 'boolean' ? (value ? 'On' : 'Off') : value);
                list.append(label, text);
            }
        },
    };
}
