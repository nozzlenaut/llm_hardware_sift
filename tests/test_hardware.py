from app.hardware import parse_macos_hardware


def test_parse_apple_silicon_hardware():
    payload = {
        "SPHardwareDataType": [
            {
                "machine_name": "MacBook Air",
                "machine_model": "Mac14,2",
                "chip_type": "Apple M2",
                "physical_memory": "16 GB",
            }
        ],
        "SPDisplaysDataType": [
            {
                "sppci_model": "Apple M2",
                "spdisplays_vram_shared": "Shared",
            }
        ],
    }

    parsed = parse_macos_hardware(payload)
    assert parsed["device_model"] == "MacBook Air"
    assert parsed["device_identifier"] == "Mac14,2"
    assert parsed["chipset"] == "Apple M2"
    assert parsed["installed_ram_gb"] == 16.0
    assert parsed["memory_type"] == "unified"
    assert parsed["gpu"] == ["Apple M2"]


def test_linux_lscpu_json_parser(monkeypatch):
    import app.hardware as module

    monkeypatch.setattr(
        module,
        "_run",
        lambda command, timeout=10: '{"lscpu":[{"field":"Architecture:","data":"aarch64"},{"field":"Model name:","data":"Cortex-A76"},{"field":"CPU(s):","data":"4"}]}'
        if command == ["lscpu", "-J"]
        else None,
    )
    details = module._linux_lscpu_details()
    assert details["architecture"] == "aarch64"
    assert details["model name"] == "Cortex-A76"
    assert details["cpu(s)"] == "4"


def test_linux_pi5_device_mapping(monkeypatch):
    import app.hardware as module

    values = {
        "/proc/device-tree/model": "Raspberry Pi 5 Model B Rev 1.0",
        "/proc/device-tree/compatible": "raspberrypi,5-model-bbrcm,bcm2712",
    }
    monkeypatch.setattr(module, "_read_text", lambda path: values.get(str(path)))
    details = module._linux_device_details()
    assert details["device_model"] == "Raspberry Pi 5 Model B Rev 1.0"
    assert details["chipset"] == "Broadcom BCM2712"
    assert details["integrated_gpu"] == "Broadcom VideoCore VII integrated GPU"
