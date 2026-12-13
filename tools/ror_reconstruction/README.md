# Реконструкция 3D из игровых ракурсов

Пайплайн собирает статический текстурированный GLB по силуэтам одного объекта, снятого с разных сторон в одну фазу движения. Проверенный пример — идущий крестьянин из Age of Empires: Definitive Edition. Параметры его камеры, палитры и объёма реконструкции находятся в [пресете](presets/villager_walk.json).

## Запуск

В подготовленной рабочей копии команда запускается из корня репозитория.

```powershell
$assets = 'D:/Games/Steam/steamapps/common/AoEDE/Assets'
.\.venv\Scripts\python.exe tools/ror_reconstruction/reconstruct.py --assets $assets
```

Чтобы получить восемь проверочных изображений и метрику совпадения силуэтов, передайте путь к Blender. Здесь указан путь к переносной сборке на компьютере пилота.

```powershell
$blender = 'D:/Develop/Rise of Rome/.tools/villager-pixal3d/render/blender-4.5.9-windows-x64/blender.exe'
.\.venv\Scripts\python.exe tools/ror_reconstruction/reconstruct.py --assets $assets --blender $blender
```

Каждый прогон создаёт отдельную папку в `assets/converted/reconstruction/` и выводит путь к `model.glb`. В ней также лежат зарегистрированные исходники `views/`, апскейлы `views_x4/`, цветовая карта `base-color.png` и протокол `result.json`. С параметром `--blender` появляются `renders/` и значения IoU по углам. `--output` меняет родительскую папку. Все производные игровые файлы остаются в локальном кэше.

## Подготовка другого компьютера

Пилот проверен на Python 3.12, PyTorch 2.5.1 с CUDA, RTX 3080 Ti и Blender 4.5.9. Следующие команды создают среду в корне рабочей копии.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r tools/ror_reconstruction/requirements.txt
```

Поместите оригинальный `RealESRGAN_x4plus.pth` в `.tools/ror_reconstruction/` или передайте `--weights` с другим путём. Скрипт проверяет SHA-256 весов. [Официальный файл Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)

## Как получен эталон

1. Из основного индексированного слоя `u_all_villager_default_walkA_x4.SLP` извлечены 32 направления первой фазы из 45. Номер кадра равен `направление × 45 + фаза`. Кадры выровнены по игровым привязкам. Падающая тень хранится в отдельном слое.
2. Real-ESRGAN увеличивает каждый холст с 172 × 172 до 688 × 688. Геометрию определяют исходные маски прозрачности, апскейленные цвета идут в текстуру.
3. Для подбора угла камеры объём строится по чётным направлениям и проверяется по нечётным. Для крестьянина максимум получился при 30°, среднее IoU на отложенных направлениях — 0,9301. Итоговый объём строится по всем 32 маскам.
4. Из объёма извлекается поверхность, затем сетка упрощается, получает UV-развёртку и цвет из видимых ракурсов. Итоговый GLB содержит 36 000 треугольников и встроенный цветовой атлас 1024 × 1024. Освещение, присутствующее в исходных спрайтах, частично сохраняется в цвете.
5. Эталонный GLB повторно открыт в Blender. При сравнении восьми отрендеренных направлений с игровыми кадрами на высоте фигуры 148 пикселей среднее перекрытие силуэтов составило **0,9515**. Эта оценка использует направления финальной реконструкции. [Метрики эталона по углам](baselines/villager_walk_phase0.json)

В подготовленной рабочей копии доступны [одобренный GLB](../../assets/converted/reconstruction/villager-reference/villager-32views.glb), [оборот на 360°](../../assets/converted/reconstruction/villager-reference/turntable-32views.mp4) и [сравнение с игровыми кадрами](../../assets/converted/reconstruction/villager-reference/comparison-32views.png). SHA-256 одобренного GLB — `51510bd56b5dbb86ad1603fe7aea5aea227dcca0d4380b1c3cf5f894e767e8dd`. Хеш идентифицирует сохранённый экземпляр. Для сравнения повторных прогонов используйте геометрию и IoU.

## Следующий объект

Скопируйте пресет и задайте `--preset путь/к/объекту.json`. `--phase` выбирает другую фазу. Пресет описывает порядок ракурсов, размер холста, точку привязки, границы расчётного объёма в пикселях исходника и перевод в метры. Для другого объекта эти значения измеряются заново. Декодер покрывает использованный набор команд основного индексированного слоя DE 4.0X, в том числе в контейнере 4.2P. Применимость к зданию, новому формату спрайтов или анимации требует отдельной проверки.

## Сравнение с Pixal3D

Для воспроизводимого сравнения сохранены [штатный граф](comparison/pixal3d/stock.json), [граф с камерой 30°](comparison/pixal3d/game_camera_30.json) и [локальный узел камеры](comparison/pixal3d/custom_nodes/ror_game_camera/__init__.py). Оба графа проверены в ComfyUI 0.48.0. На тех же восьми направлениях среднее IoU составило 0,7527 и 0,8682 соответственно.

Входами обоих графов служат четыре PNG из `views/`. В папке `ComfyUI/input` назовите кадр `08.png` как `ror_villager_front.png`, `16.png` как `ror_villager_left.png`, `24.png` как `ror_villager_back.png` и `00.png` как `ror_villager_right.png`. Для второго графа поместите папку `ror_game_camera` в `ComfyUI/custom_nodes/`. Графы содержат имена весов и ссылки на модели. [Документация Pixal3D](https://docs.comfy.org/tutorials/3d/pixal3d)
