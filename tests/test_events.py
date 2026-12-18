"""Synthetic world-space tracks for contact detection."""

import unittest
from pathlib import Path
from unittest.mock import mock_open, patch
from xml.etree import ElementTree

import numpy as np

from omnimo.core.clip import MotionClip, MotionMetadata
from omnimo.core.skeleton import Skeleton
from omnimo.events import contact_indices, contacts, plot_contacts


class Native:
    names = ["Marker"]
    parents = [-1]
    fps = 10.0
    units = "cm"
    up = "Z"

    def __init__(self):
        self.positions = np.array([[[0., 0., 10.]], [[1., 0., 10.]]])

    def __len__(self):
        return len(self.positions)


class TestEvents(unittest.TestCase):
    def setUp(self):
        skeleton = Skeleton.from_hierarchy([("Toe", None, np.zeros(3))])
        xyz = np.zeros((8, 1, 3))
        xyz[:, 0, 0] = [0, 0, 0, 0, 0, 0, .1, .2]
        xyz[:, 0, 1] = [0, 0, .1, .1, 0, 0, 0, 0]
        poses = np.tile(np.eye(3), (8, 1, 1, 1))
        self.clip = MotionClip(skeleton, poses, xyz, 10., MotionMetadata("synthetic"))

    def test_plant_step_slide_and_filter(self):
        masks = contacts(self.clip, ["Toe", "Absent"], ground=0)
        self.assertIsNone(masks["Absent"])
        self.assertEqual(masks["Toe"].dtype, np.bool_)
        np.testing.assert_array_equal(masks["Toe"], [1, 1, 0, 0, 0, 1, 0, 0])
        ids = contact_indices(self.clip, "Toe", ground=0, min_frames=2)
        np.testing.assert_array_equal(ids["Toe"], [0, 1])
        self.assertEqual(contact_indices(self.clip, "Toe", ground=-1)["Toe"].size, 0)
        self.assertIsNone(contact_indices(self.clip, "Toe")["Toe"])

    def test_unobserved_and_relative(self):
        self.clip.metadata.tags["mapped_joints"] = []
        self.assertIsNone(contacts(self.clip, "Toe", ground=0)["Toe"])
        self.clip.metadata.tags.clear()
        self.clip.metadata.coordinate_space = "root_relative"
        self.assertIsNone(contacts(self.clip, "Toe", ground=0)["Toe"])

    def test_native_units_axis_fps(self):
        native = Native()
        self.assertTrue(contacts(native, "Marker", ground=10)["Marker"].all())
        native.fps = 30.
        self.assertFalse(contacts(native, "Marker", ground=10)["Marker"].any())
        native.units = "unknown"
        self.assertIsNone(contacts(native, "Marker", ground=10)["Marker"])
        limits = dict(height=1, speed=31)
        self.assertTrue(contacts(native, "Marker", ground=10, **limits)["Marker"].all())
        native.up = "unknown"
        self.assertIsNone(contacts(native, "Marker", ground=10, **limits)["Marker"])

    def test_invalid_limits(self):
        for options in (dict(height=-1), dict(speed=np.nan), dict(min_frames=0)):
            with self.assertRaises(ValueError):
                contacts(self.clip, "Toe", ground=0, **options)

    def test_headless_plot(self):
        with patch.object(Path, "open", mock_open()) as opened:
            plot_contacts(self.clip, ["Toe", "<missing>"], "events.svg", ground=0)
        opened.assert_called_once_with("x", encoding="utf-8")
        svg = opened().write.call_args.args[0]
        root = ElementTree.fromstring(svg)
        self.assertEqual(len(root.findall("{*}polyline")), 2)
        for label in ("&lt;missing&gt;", "Unavailable", "10 fps", "limit 0.2"):
            self.assertIn(label, svg)
