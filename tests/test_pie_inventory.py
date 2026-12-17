from zipfile import ZipFile

from tools.audit_pie import actions, inventory


def test_audit_keeps_contiguous_recordings_grouped_and_test_labels_unread(tmp_path):
    path = tmp_path / "piemini.zip"
    with ZipFile(path, "w") as archive:
        for index in range(2):
            archive.writestr(
                f"annotations_attributes/set01/video_{index}_attributes.xml",
                '<ped_attributes><pedestrian crossing="1" /></ped_attributes>',
            )
        archive.writestr("annotations_attributes/set03/video_0_attributes.xml", "sealed")
    groups = inventory(path, "_attributes.xml", actions)["recording_groups"]
    assert groups["set01"] == {"split": "development", "clips": 2, "counts": {"crossing": 2}}
    assert groups["set03"] == {"split": "test", "clips": 1}
