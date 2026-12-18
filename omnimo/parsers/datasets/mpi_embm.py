"""Map MPI emotional body motion from centimetre BVH with observed wrists."""
from omnimo.parsers._retarget import LIMB_DIRECTION_JOINTS
from omnimo.parsers.bvh_parser import BvhParser


class MPIEmbmParser(BvhParser):
    """Read an MPI-EMBM BVH without inventing fingers or accepting truncation."""

    DATASET_NAME = 'mpi_embm'
    ROOT_RETARGET = True
    ROOT_ORIGIN = 'world-floor'
    HAS_HANDS = False
    FIT_SUBTREES = frozenset({'arm'})
    BODY_DIRECTION_JOINTS = LIMB_DIRECTION_JOINTS
    SJS_MAPPING = {
        'Hips': 'Hips', 'Chest': 'Spine', 'Chest2': 'Chest',
        'Chest4': 'UpperChest', 'Neck': 'Neck', 'Head': 'Head',
        'LeftCollar': 'LeftShoulder', 'LeftShoulder': 'LeftUpperArm',
        'LeftElbow': 'LeftLowerArm', 'LeftWrist': 'LeftHand',
        'RightCollar': 'RightShoulder', 'RightShoulder': 'RightUpperArm',
        'RightElbow': 'RightLowerArm', 'RightWrist': 'RightHand',
        'LeftHip': 'LeftUpperLeg', 'LeftKnee': 'LeftLowerLeg',
        'LeftAnkle': 'LeftFoot', 'LeftToe': 'LeftToes',
        'RightHip': 'RightUpperLeg', 'RightKnee': 'RightLowerLeg',
        'RightAnkle': 'RightFoot', 'RightToe': 'RightToes',
    }
