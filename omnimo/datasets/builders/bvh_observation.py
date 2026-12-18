"""Direct BVH channel evidence shared by body-only corpus builders."""
import hashlib
from pathlib import Path


def observation_header_sha(path: Path, mapping: dict[str, str]) -> str:
    """Refuse a source whose channels do not justify the declared body mask."""
    header = []
    channels: dict[str, set[str]] = {}
    joint = ''
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            header.append(line)
            words = line.split()
            if words and words[0] == 'MOTION':
                break
            if words and words[0] in {'ROOT', 'JOINT'}:
                joint = words[1]
            if words and words[0] == 'CHANNELS':
                channels[joint] = set(words[2:])
    for source in mapping:
        if not {'Xrotation', 'Yrotation', 'Zrotation'} <= channels.get(source, set()):
            raise ValueError(f'{path.name}: missing captured rotation channels for {source}')
    hips = next(source for source, target in mapping.items() if target == 'Hips')
    if not {'Xposition', 'Yposition', 'Zposition'} <= channels.get(hips, set()):
        raise ValueError(f'{path.name}: missing captured pelvis translation channels')
    return hashlib.sha256(''.join(header).encode()).hexdigest()


