import argparse
from parse_config import ConfigParser
import os
import socket
import vtk
import numpy as np

def create_lock_file(name):
    f = open(name, "w")
    f.write(socket.gethostname())
    f.close()

def delete_lock_file(name):
    if os.path.exists(name):
        os.remove(name)

def random_transform(config):
    min_x = config['process_3d']['min_x_angle']
    max_x = config['process_3d']['max_x_angle']
    min_y = config['process_3d']['min_y_angle']
    max_y = config['process_3d']['max_y_angle']
    min_z = config['process_3d']['min_z_angle']
    max_z = config['process_3d']['max_z_angle']

    rx = np.double(np.random.randint(min_x, max_x, 1))
    ry = np.double(np.random.randint(min_y, max_y, 1))
    rz = np.double(np.random.randint(min_z, max_z, 1))
    scale = np.double(np.random.uniform(1.4, 1.9, 1))
    tx = np.double(np.random.randint(-20, 20, 1))
    ty = np.double(np.random.randint(-20, 20, 1))

    return rx, ry, rz, scale, tx, ty

def process_custom_file(config, file_path, landmark_path, output_dir):
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    
    o_dir_image = output_dir + '/images/'
    o_dir_lm = output_dir + '/2D LM/'
    if not os.path.exists(o_dir_image):
        os.makedirs(o_dir_image)
    if not os.path.exists(o_dir_lm):
        os.makedirs(o_dir_lm)

    lock_file = o_dir_image + base_name + '.lock'

    if not os.path.isfile(file_path):
        print(file_path, ' could not read')
        return False

    if os.path.isfile(lock_file):
        print(base_name, ' is locked - skipping')
        return True
    create_lock_file(lock_file)
    print('Rendering ', base_name)

    win_size = config['data_loader']['args']['image_size']
    off_screen_rendering = config['preparedata']['off_screen_rendering']
    n_views = config['data_loader']['args']['n_views']
    slack = 5

    # Load Landmarks: Custom Format "Label,X,Y,Z"
    points = vtk.vtkPoints()
    lms = vtk.vtkPolyData()

    if not os.path.exists(landmark_path):
        print(f"Landmark file {landmark_path} not found")
        return False

    landmark_list = []
    with open(landmark_path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split(",")
            if len(parts) >= 4:
                # Assume Format: Label, X, Y, Z
                label = parts[0]
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                landmark_list.append({'label': label, 'coords': (x, y, z)})
            elif len(parts) == 3:
                 # Fallback to X, Y, Z (no label)
                 # Assign a dummy label based on index if needed, or simply append
                 # For consistent ordering, this is risky if mixed, but let's handle simple XYZ
                 x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                 landmark_list.append({'label': str(len(landmark_list)), 'coords': (x, y, z)})

    # Sort landmarks by label to ensure consistent order across files
    # Note: This assumes the labels are consistent (e.g. "Al", "Ch", "End", "Ex"...)
    # If duplicates exist (e.g. two "Al"), the stability of sort (or secondary criteria) matters.
    # Python's sort is stable. However, relying on alphabetical sort of labels 
    # might be different from "anatomical" order. But consistent alphabet sort is safer than random input order.
    # For now, we sort alphabetically by Label.
    landmark_list.sort(key=lambda x: x['label'])

    print(f"Loaded {len(landmark_list)} points. Sorted by label.")
    for lm in landmark_list:
        x, y, z = lm['coords']
        points.InsertNextPoint(x, y, z)
    
    lms.SetPoints(points)
    del points

    # Load PLY
    reader = vtk.vtkPLYReader()
    reader.SetFileName(file_path)
    reader.Update()

    pd = reader.GetOutput()
    # Check if we have scalars (colors)
    if pd.GetPointData().GetScalars() is None:
        # If no colors, maybe set a default color or calculate normals
        pass

    # Initialize Camera
    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    ren.GetActiveCamera().SetPosition(0, 0, 1)
    ren.GetActiveCamera().SetFocalPoint(0, 0, 0)
    ren.GetActiveCamera().SetViewUp(0, 1, 0)
    ren.GetActiveCamera().SetParallelProjection(1)

    # Initialize RenderWindow
    ren_win = vtk.vtkRenderWindow()
    ren_win.AddRenderer(ren)
    ren_win.SetSize(win_size, win_size)
    ren_win.SetOffScreenRendering(off_screen_rendering)

    # Initialize Transform
    t = vtk.vtkTransform()
    t.Identity()
    t.Update()

    # Transform
    trans = vtk.vtkTransformPolyDataFilter()
    trans.SetInputData(pd)
    trans.SetTransform(t)
    trans.Update()

    trans_lm = vtk.vtkTransformPolyDataFilter()
    trans_lm.SetInputData(lms)
    trans_lm.SetTransform(t)
    trans_lm.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(trans.GetOutput())

    actor_text = vtk.vtkActor()
    actor_text.SetMapper(mapper)
    # If using texture from BMP (original method), we would load it. 
    # Here we assume vertex colors or just geometry.
    if pd.GetPointData().GetScalars():
        mapper.ScalarVisibilityOn()
    else:
        actor_text.GetProperty().SetColor(0.8, 0.8, 0.8) # Grey default

    actor_text.GetProperty().SetAmbient(0.5)
    actor_text.GetProperty().SetSpecular(0.1)
    actor_text.GetProperty().SetDiffuse(0.5)
    ren.AddActor(actor_text)

    actor_geometry = vtk.vtkActor()
    actor_geometry.SetMapper(mapper)
    ren.AddActor(actor_geometry)

    w2if = vtk.vtkWindowToImageFilter()
    w2if.SetInput(ren_win)
    writer_png = vtk.vtkPNGWriter()
    writer_png.SetInputConnection(w2if.GetOutputPort())

    scale = vtk.vtkImageShiftScale()
    scale.SetOutputScalarTypeToUnsignedChar()
    scale.SetInputConnection(w2if.GetOutputPort())
    scale.SetShift(0)
    scale.SetScale(-255)

    writer_png_2 = vtk.vtkPNGWriter()
    writer_png_2.SetInputConnection(scale.GetOutputPort())

    for view in range(n_views):
        name_rgb = o_dir_image + base_name + '_' + str(view) + '.png'
        name_geometry = o_dir_image + base_name + '_' + str(view) + '_geometry.png'
        name_depth = o_dir_image + base_name + '_' + str(view) + '_zbuffer.png'
        name_2dlm = o_dir_lm + base_name + '_' + str(view) + '.txt'

        if not os.path.isfile(name_rgb):
            rx, ry, rz, s, tx, ty = random_transform(config)

            t.Identity()
            t.RotateY(ry)
            t.RotateX(rx)
            t.RotateZ(rz)
            t.Update()
            trans.Update()
            trans_lm.Update()

            # Bounding box calc (same as original)
            zmin = trans.GetOutput().GetBounds()[4]
            zmax = trans.GetOutput().GetBounds()[5]
            # Assumed bounds for normalization
            # xmin, xmax etc from original code are -150 to 150. 
            # We can use actual bounds or keep assumption.
            bds = trans.GetOutput().GetBounds()
            xlen = bds[1] - bds[0]
            ylen = bds[3] - bds[2]

            cx = 0
            cy = 0
            extend_factor = 1.0
            side_length = max([xlen, ylen, 150]) * extend_factor # 150 is from original default
            zoom_fac = win_size / side_length

            ren.GetActiveCamera().SetParallelScale(side_length / 2)
            ren.GetActiveCamera().SetPosition(cx, cy, 500)
            ren.GetActiveCamera().SetFocalPoint(cx, cy, 0)
            ren.GetActiveCamera().SetClippingRange(500 - zmax - slack, 500 - zmin + slack)

            # Save RGB
            w2if.SetInputBufferTypeToRGB()
            actor_geometry.SetVisibility(False)
            actor_text.SetVisibility(True)
            mapper.Modified()
            ren.Modified()
            ren_win.Render()
            w2if.Modified()
            writer_png.SetFileName(name_rgb)
            writer_png.Write()

            # Save Geometry (Mask?) - Original code saves this.
            # Usually geometry render is just white? Original code re-enables actor_geometry.
            actor_text.SetVisibility(False)
            actor_geometry.SetVisibility(True)
            mapper.Modified()
            ren.Modified()
            ren_win.Render()
            w2if.Modified()
            writer_png.SetFileName(name_geometry)
            writer_png.Write()

            # Save Depth
            ren.Modified()
            ren_win.Render()
            w2if.SetInputBufferTypeToZBuffer()
            w2if.Modified()
            writer_png_2.SetFileName(name_depth)
            writer_png_2.Write()

            actor_geometry.SetVisibility(False)
            actor_text.SetVisibility(True)
            ren.Modified()

            # Write projected landmarks
            f_lm = open(name_2dlm, 'w')
            t_lm = trans_lm.GetOutput()
            for i in range(t_lm.GetNumberOfPoints()):
                x_pos = t_lm.GetPoint(i)[0]
                y_pos = t_lm.GetPoint(i)[1]
                
                # Check consistency with original code Projection
                # code: (x - cx) * zoom + win/2
                # In original, cx=0.
                x_pos_screen = (x_pos - cx) * zoom_fac + win_size / 2
                y_pos_screen = -(y_pos - cy) * zoom_fac + win_size / 2
                
                line = f"{x_pos_screen} {y_pos_screen}\n"
                f_lm.write(line)
            f_lm.close()

    delete_lock_file(lock_file)

def prepare_custom_data(config):
    print('Preparing Custom PLY data')
    raw_dir = config['preparedata']['raw_data_dir']
    output_dir = config['preparedata']['processed_data_dir']
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Find .ply files
    files = [f for f in os.listdir(raw_dir) if f.endswith('.ply')]
    print(f"Found {len(files)} ply files.")

    processed_files = []
    for f in files:
        full_path = os.path.join(raw_dir, f)
        lm_path = os.path.join(raw_dir, os.path.splitext(f)[0] + '_lms.txt')
        
        # If specific name like 21.ply, check 21_lms.txt or 21.txt
        # The user said 21.ply and sent landmarks. We created 21_lms.txt.
        if not os.path.exists(lm_path):
             # Try other naming conventions if needed
             lm_path_alt = os.path.join(raw_dir, os.path.splitext(f)[0] + '.txt')
             if os.path.exists(lm_path_alt):
                 lm_path = lm_path_alt

        print(f"Processing {f} with landmarks {lm_path}")
        process_custom_file(config, full_path, lm_path, output_dir)
        
        # For dataset split, we need relative paths in the output_dir '2D LM'
        # process_custom_file creates subdirs in output_dir/ '2D LM' / base_name / ...
        # wait, original process_file_bu_3dfe: o_dir_lm = output_dir + '/2D LM/' + name_path (dirname of input)
        # Here we use base_name.
        # So we should add the directory relative to '2D LM'
        processed_files.append('2D LM/' + os.path.splitext(f)[0])

    # Create train/test split lists
    # Use base filename only, FaceDataset expects flat structure in images/ and 2D LM/
    train_file = os.path.join(output_dir, "dataset_train.txt")
    test_file = os.path.join(output_dir, "dataset_test.txt")
    
    with open(train_file, 'w') as f:
        for f_name in files:
            base_name = os.path.splitext(f_name)[0]
            f.write(base_name + '\n')
            
    with open(test_file, 'w') as f:
        for f_name in files:
            base_name = os.path.splitext(f_name)[0]
            f.write(base_name + '\n')

def main(config):
    prepare_custom_data(config)

if __name__ == '__main__':
    args = argparse.ArgumentParser(description='Deep-MVLM Custom Data Prep')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path')
    
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')

    cfg_global = ConfigParser(args)
    main(cfg_global)