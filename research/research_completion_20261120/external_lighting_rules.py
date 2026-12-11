"""Small explicit port of RoboSaGA's lighting-only sampling rule.

This is NOT a full RoboSaGA benchmark reproduction. No upstream code executes.
Only existing XML light diffuse RGB values change, once per episode.
"""
import hashlib
from pathlib import Path
import random
import xml.etree.ElementTree as ET

SOURCE_URL = 'https://raw.githubusercontent.com/Zheyu-Zhuang/RoboSaGA/master/robosuite/robosuite/utils/saga_utils.py'
SOURCE_SHA256 = '542701928faf848ffc7c30eb3444ca3c5b76a6123657692b59fe35a51309643b'
SNAPSHOT = Path(__file__).parent / 'upstream/saga_utils.py.source.txt'


def source_check():
    assert hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() == SOURCE_SHA256, 'Upstream snapshot changed'


def nonlighting_signature(xml):
    root = ET.fromstring(xml)
    for light in root.iter('light'): light.attrib.pop('diffuse', None)
    return ET.tostring(root, encoding='unicode')


def lighting_xml(xml, seed):
    source_check()
    root = ET.fromstring(xml)
    rng = random.Random(seed)
    samples = []
    for light in root.iter('light'):
        rgb = [rng.uniform(.1, .8) for _ in range(3)]
        light.set('diffuse', ' '.join(str(x) for x in rgb))
        samples.append(dict(name=light.get('name'), diffuse=rgb))
    assert samples, 'No existing lights in scene; adding lights would change the protocol'
    result = ET.tostring(root, encoding='unicode')
    assert nonlighting_signature(result) == nonlighting_signature(xml), 'Unexpected nonlighting XML edit'
    return result, samples
