def route_images(images, gpus_per_machine, patch_size):
    """Route each image to the least-loaded GPU (by patches) on its machine; return assignments and final loads."""
    n_machines = 0
    for img in images:
        n_machines = max(n_machines, img["machine"] + 1)

    loads = [[0] * gpus_per_machine for _ in range(n_machines)]
    assignment = []

    for img in images:
        m = img["machine"]
        patches = (img["width"] // patch_size) * (img["height"] // patch_size)
        g = min(range(gpus_per_machine), key=lambda i: loads[m][i])
        loads[m][g] += patches
        assignment.append((m, g, patches))

    return {"assignment": assignment, "loads": loads}