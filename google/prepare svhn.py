import os
import argparse
import h5py
import numpy as np
import shutil
import csv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--svhn_root",
        type=str,
        default=r"D:/Магистратура/Семестр 2/МО/Лабораторная работа №4/google/extra",
        help="Папка с PNG и digitStruct.mat"
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default=r"D:/Магистратура/Семестр 2/МО/Лабораторная работа №4/google/data/extra",
        help="Куда сохранить images/ и labels.csv"
    )
    return parser.parse_args()


def read_digit_struct(mat_path):
    f = h5py.File(mat_path, 'r')
    digitStruct = f['digitStruct']

    # читаем имена
    names = []
    for ref in digitStruct['name']:
        name_ref = ref[0] if isinstance(ref, np.ndarray) else ref
        val = f[name_ref][()]
        name_str = val.tobytes().decode('utf-8').rstrip('\x00')  # удаляем нули
        names.append(name_str)

    # читаем bbox
    bboxes_refs = digitStruct['bbox']
    samples = []

    for i in range(len(names)):
        ref = bboxes_refs[i][0] if isinstance(bboxes_refs[i], np.ndarray) else bboxes_refs[i]
        bbox_group = f[ref]

        def read_field(field):
            val = bbox_group[field]
            # одно значение
            if val.shape[0] == 1:
                if isinstance(val[0], h5py.Reference):
                    return int(f[val[0]][()][0][0])
                else:
                    return int(val[0][0])
            else:
                # несколько значений
                results = []
                for v in val:
                    if isinstance(v[0], h5py.Reference):
                        results.append(int(f[v[0]][()][0][0]))
                    else:
                        results.append(int(v[0]))
                return results

        label  = read_field('label')
        left   = read_field('left')
        top    = read_field('top')
        width  = read_field('width')
        height = read_field('height')

        # приводим к спискам
        if not isinstance(label, list):
            label  = [label]
            left   = [left]
            top    = [top]
            width  = [width]
            height = [height]

        for l, lx, ty, w, h in zip(label, left, top, width, height):
            samples.append({'name': names[i], 'label': l, 'left': lx, 'top': ty, 'width': w, 'height': h})

    return samples


def main():
    args = parse_args()

    images_out = os.path.join(args.out_root, 'images')
    os.makedirs(images_out, exist_ok=True)

    mat_path = os.path.join(args.svhn_root, 'digitStruct.mat')
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"digitStruct.mat not found in {args.svhn_root}")

    samples = read_digit_struct(mat_path)

    csv_path = os.path.join(args.out_root, 'labels.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['filename', 'label', 'left', 'top', 'width', 'height'])
        writer.writeheader()

        copied = set()

        for s in samples:
            filename = s['name'].replace('\x00', '').strip()  # убираем нули и пробелы
            src = os.path.join(args.svhn_root, filename)
            dst = os.path.join(images_out, filename)

            if not os.path.exists(src):
                print(f"[WARN] File does not exist: {src}")
                continue

            if filename not in copied:
                shutil.copy(src, dst)
                copied.add(filename)

            writer.writerow({
                'filename': filename,
                'label': s['label'],
                'left': s['left'],
                'top': s['top'],
                'width': s['width'],
                'height': s['height']
            })

    print(f"Saved {len(samples)} samples to {args.out_root}")


if __name__ == '__main__':
    main()
