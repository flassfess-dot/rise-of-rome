# Реконструкция 3D из игровых ракурсов

[Отделение щитов у пяти юнитов](shield_batch/README.md) описывает выбор масок P3-SAM по 32 ракурсам, восстановление руки и повторную проверку походки.

[Доработка сетки и проверка на GPU](REFINEMENT.md) описывает второй проход по всем ракурсам, восстановление тонких деталей, проверку в Blender и сводку результатов.

[Повторная подгонка крестьянина, льва и жреца](PILOTS.md) показывает, как уточнить силуэт на прежнем скелете и проверить руки, опору и растяжение одежды.

[Ночная очередь на CPU](NIGHT.md) собирает семейства юнитов без нейросети и сохраняет локальную галерею сравнений с игровыми спрайтами.

Пайплайн собирает текстурированный GLB по игровым ракурсам одного объекта. Можно восстановить одну позу или собрать все фазы в [анимированный цикл](#полный-цикл-ходьбы). Проверенный пример — идущий крестьянин из Age of Empires: Definitive Edition. Параметры его камеры, палитры и объёма реконструкции находятся в [пресете](presets/villager_walk.json).

[Опыт реконструкции крестьянина и жреца](LESSONS.md) поможет проверить модель после перезапуска и определить, когда достаточно поправить веса, а когда нужно восстановить форму ткани или разделить поверхности.

[Ходьба жреца](PRIEST.md) показывает, как восстановить единый скелет из смещённых по фазе ракурсов, управлять длинной рясой и сохранить жёсткость посоха.

[Ходьба льва](LION.md) показывает, как восстановить движение четырёх лап и хвоста на одной сетке и проверить форму лап после устранения пересечений.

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

## Полный цикл ходьбы

В игровой таблице `Data/empires.dat` запись № 665 `Villager Default Walk` задаёт 45 фаз по 15 мс и 32 направления. Один цикл длится 0,675 с при базовой скорости воспроизведения. Каждая фаза использует свои 32 изображения для силуэтов и запекания цвета. У всех фаз единая камера, масштаб и игровая точка привязки.

Команда запускается из корня ветки с подготовленным окружением. Для записи MP4 нужен FFmpeg с кодировщиком `libx264`.

```powershell
$assets = 'D:/Games/Steam/steamapps/common/AoEDE/Assets'
$blender = 'D:/Develop/Rise of Rome/.tools/villager-pixal3d/render/blender-4.5.9-windows-x64/blender.exe'
$cycle = 'assets/converted/reconstruction/villager-walk-cycle'
.\.venv\Scripts\python.exe tools/ror_reconstruction/reconstruct_cycle.py --assets $assets --output $cycle --frame-ms 15 --blender $blender
```

Команда сохраняет каждую завершённую фазу и при повторном запуске проверяет её перед продолжением. GLB содержит клип `Walk` с пошаговым переключением 45 текстурированных сеток. Каждая сетка имеет собственную UV-развёртку и атлас. Такая форма хранит исходные позы и позволяет осматривать движение с любой стороны. Для редактирования движения по костям доступна [отдельная скелетная версия](#одна-модель-со-скелетом).

Blender открывает готовый GLB и проверяет активную сетку каждой фазы и переход к началу. Затем все 1 440 рендеров проецируются в координаты исходных кадров для измерения IoU и замыкания цикла. Ролик показывает четыре синхронные камеры в игровом темпе. В замедлении все 32 направления собраны по четыре, и на каждом виден цикл целиком. В конце камера обходит идущую фигуру на 360°. В круговой проходке поступательная скорость для показа на плоскости оценена по движению опорных стоп. Сам клип сохранён с игровой точкой привязки на месте.

[Видео ходьбы](../../assets/converted/reconstruction/villager-walk-cycle/walk-cycle.mp4) · [Анимированный GLB](../../assets/converted/reconstruction/villager-walk-cycle/walk.glb) · [Результаты проверки цикла](baselines/villager_walk_cycle.json)

## Одна модель со скелетом

Скелетная версия использует одну сетку первой фазы, 36 000 треугольников, одну UV-развёртку и встроенный атлас 1024 × 1024. Каждая вершина имеет до четырёх весов. Скелет содержит 25 костей, включая кисти, стопы, пальцы ног и четыре кости подола. В клипе `Walk` сохранены вращения костей и движение таза для каждой из 45 поз. Возврат к первой позе на 0,675 с замыкает цикл.

Вращения и общие для всего цикла веса подбираются по поверхностям предыдущей реконструкции и игровым силуэтам всех 32 направлений. Оптимизация учитывает высоту опорной стопы, плавность между соседними фазами и растяжение поверхности около суставов. Цвет каждого участка общего атласа собирается из видимых игровых ракурсов на протяжении шага.

Команда использует готовый покадровый цикл с его рендерами Blender. Кэш пространственных измерений по умолчанию сохраняется в `.tools/ror_reconstruction/rig-observations`.

```powershell
$cycle = 'assets/converted/reconstruction/villager-walk-cycle'
$rig = 'assets/converted/reconstruction/villager-rigged-walk'
$blender = 'D:/Develop/Rise of Rome/.tools/villager-pixal3d/render/blender-4.5.9-windows-x64/blender.exe'
.\.venv\Scripts\python.exe tools/ror_reconstruction/build_rig.py $cycle $rig --blender $blender
```

[Скелетный GLB](../../assets/converted/reconstruction/villager-rigged-walk/villager-rig.glb) открывается в программах с поддержкой glTF skin. В [редактируемой сцене Blender](../../assets/converted/reconstruction/villager-rigged-walk/villager-rig.blend) позы занимают кадры 0–44, ключ на кадре 45 повторяет начало. На [сравнительном видео](../../assets/converted/reconstruction/villager-rigged-walk/walk-rig-comparison.mp4) обе модели сняты с одинаковым светом, масштабом, наклоном камеры и игровой привязкой. Крупные планы показаны рядом, а в обзоре всех 32 направлений покадровая версия находится сверху. В последнем фрагменте поверх скелетной модели видны её анимированные кости. [Измерения полного сравнения](baselines/villager_skeletal_walk.json)

## Проверка готового скелетного GLB

Проверка заново открывает экспорт и использует сохранённые камеры. В папке `audit` будут отчёты по формату, геометрии, суставам и одежде. Параметры `$cycle`, `$rig` и `$blender` приведены выше. На проверенном компьютере дополнительные инструменты находятся на диске D.

```powershell
$qa = 'D:/Develop/Rise of Rome/.tools/villager-qa'
$audit = "$rig/audit"
$model = "$qa/segformer_b2_clothes"
$vision = 'D:/Develop/Rise of Rome/.tools/villager-pixal3d/runtime/ComfyUI_windows_portable/python_embeded/python.exe'
$pose = "$qa/pose-env/Scripts/python.exe"
.\.venv\Scripts\python.exe tools/ror_reconstruction/audit_export.py "$rig/villager-rig.glb" "$audit/khronos.json" --validator "$qa/khronos/node_modules/gltf-validator" --clean-copy "$audit/villager-rig-clean.glb"
& $blender --background --factory-startup --python-exit-code 1 --python tools/ror_reconstruction/audit_mesh.py -- $rig "$audit/geometry.json" --compare "$audit/villager-rig-clean.glb"
& $vision tools/ror_reconstruction/audit_cloth.py $cycle $rig "$audit/clothing.json" --model $model --device cuda
& $pose tools/ror_reconstruction/audit_pose.py $cycle $rig "$audit/pose.json" --model "$qa/pose_landmarker_full.task"
& $vision tools/ror_reconstruction/review_walk_audit.py $cycle $rig $audit --model $model --output "$audit/walk-audit.png"
```

- Файл проверяет официальный пакет `gltf-validator@2.0.0-dev.3.10`. Опция `--clean-copy` нормализует индексы с нулевым весом, целевое назначение буферов и положение узла меша в иерархии этого экспортёра. Blender сравнивает координаты вершин исходного GLB и копии во всех ключевых позах и посередине каждого перехода. [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator)
- Blender ищет сквозные пересечения несоседних треугольников в 45 ключевых позах и 45 промежуточных, включая замыкание цикла. Треугольники по обе стороны UV-шва считаются соседями при общей координате вершины в исходной позе с округлением до микрометра. Проверка отбирает пересечения плоскостей с допуском 0,1 мм. Отдельная пометка для повязки использует цвет атласа, высоту и веса костей ног. Точки в отчёте заданы в мировых координатах Blender в метрах. Касания, поверхности тела под соединённым с ним подолом и времена между выборками требуют отдельной оценки.
- Синяя маска измеряет видимую окрашенную часть повязки при игровой привязке без выравнивания по кадру. Коричневый пояс в эту маску не входит. В режиме с `--model` SegFormer обрабатывает и оригиналы, и рендеры на одинаковом нейтральном фоне. Использованы локальные `config.json`, `preprocessor_config.json` и `model.safetensors` из ревизии `584abc1e1d260e23c0fc627c5217a09b2b461046` с PyTorch и Transformers. Нейросеть обучена на фотографиях. Категорию одежды проверяют по исходному игровому кадру. [SegFormer для одежды](https://huggingface.co/mattmdjaga/segformer_b2_clothes)
- Для позы используется `mediapipe==1.4.0` в отдельной среде Python. Детектор работает на независимых кадрах. Сравнение включает координаты плеч, локтей, кистей, тазобедренных суставов, коленей и лодыжек, когда обе оценки видимости и присутствия не ниже 0,65. Ошибка выражена в долях высоты исходного персонажа на экране. Пропуски детектора записываются отдельно. [Документация Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) · [Модель Full, ревизия 1](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)

[Сводка прогона](baselines/villager_walk_audit.json) · [Наглядное сравнение](../../assets/converted/reconstruction/villager-rigged-walk/audit/walk-audit.png)

## Исправление рук и подмышек

У исходной скелетной модели оболочка руки слишком низко соединялась с грудной клеткой. Исправление использует сечения исходного меша и движения костей, чтобы восстановить внутренние поверхности рук и боков. Наружную форму подбирает по объёмам всех 45 фаз и 32 камер. Веса плеча и грудной клетки сглаживаются по связности сетки. Там, где Blender обнаруживает пересечение во время шага или при отведении рук на 55°, подгонка отступает к форме с гарантированным для этих проверок зазором. После этого текстура верхней части тела заново проецируется с игровых изображений.

```powershell
$cycle = 'assets/converted/reconstruction/villager-walk-cycle'
$rig = 'assets/converted/reconstruction/villager-rigged-walk'
$out = 'assets/converted/reconstruction/villager-walk-arm-clearance'
$blender = 'D:/Develop/Rise of Rome/.tools/villager-pixal3d/render/blender-4.5.9-windows-x64/blender.exe'
$validator = 'D:/Develop/Rise of Rome/.tools/villager-qa/khronos/node_modules/gltf-validator'
.\.venv\Scripts\python.exe tools/ror_reconstruction/polish_arm_rig.py $cycle $rig $out --blender $blender --validator $validator --review
```

Команда сохраняет отдельный GLB с исходным клипом `Walk`. Для проверки нужны исходные игровые кадры, готовый скелетный экспорт и кэш `rig-observations` из предыдущего этапа. С `--review` выполняются рендер всех камер, проверка 45 ключевых и 45 промежуточных поз, тест плеч на однотонном материале и сравнение с игрой. Положение просвета оценивается по фоновым пикселям между участками силуэта в двух одинаковых окнах около плеч. IoU считается по сумме пикселей. Сечение на высоте 1,20 м измеряет расстояние между поверхностями в мировых координатах модели. Скрытая форма подмышки реконструирована. Её проверяют по движению и по тем направлениям, где в игре виден просвет.

Проверка сверяет хэш модели с протоколом Blender и отклоняет экспорт, если руки соединяются с грудной клеткой на уровне сечения, теряют соединение в плечах или пересекают другую поверхность при тестовом движении. На этом персонаже прежняя модель не проходит проверку, исправленная проходит. Общий аудит по-прежнему находит пересечение повязки с ногами в 21 из 45 ключевых поз.

[Кадр и сечения](../../assets/converted/reconstruction/villager-walk-arm-clearance/arm-comparison.png) · [Видео движения](../../assets/converted/reconstruction/villager-walk-arm-clearance/arm-comparison.mp4) · [Сводка проверки](baselines/villager_walk_arms.json)


## Проверка повязки в движении

Основа этого этапа — скелетная модель с исправленными подмышками и её отчёт `geometry.json`. Повязка и ноги входят в общую сетку. Для этого рига скрипт строит плавный переход от тазовых костей к каждой ноге и на RTX подбирает веса вершин по всем 45 фазам. Четыре кости повязки управляют складками. После экспорта Blender ищет сквозные пересечения несоседних треугольников по всей модели. В местах пересечений веса локально приближаются к плавной привязке, затем проверка повторяется.

```powershell
$cycle = 'assets/converted/reconstruction/villager-walk-cycle'
$before = 'assets/converted/reconstruction/villager-walk-arm-clearance'
$after = 'assets/converted/reconstruction/villager-walk-wrap-clearance'
$blender = 'D:/Develop/Rise of Rome/.tools/villager-pixal3d/render/blender-4.5.9-windows-x64/blender.exe'
$validator = 'D:/Develop/Rise of Rome/.tools/villager-qa/khronos/node_modules/gltf-validator'
.\.venv\Scripts\python.exe tools/ror_reconstruction/fit_wrap.py $before $after --blender $blender
& $blender --background --factory-startup --threads 4 --python-exit-code 1 --python tools/ror_reconstruction/audit_wrap_motion.py -- "$after/villager-rig.glb" "$before/rendered/render.json" "$after/motion-ms.json" --substeps 15 --require-clear
.\.venv\Scripts\python.exe tools/ror_reconstruction/audit_export.py "$after/villager-rig.glb" "$after/khronos.json" --validator $validator
& $blender --background --factory-startup --threads 4 --python-exit-code 1 --python tools/ror_reconstruction/render_rig.py -- $cycle $after
& $blender --background --factory-startup --threads 4 --python-exit-code 1 --python tools/ror_reconstruction/audit_mesh.py -- $after "$after/geometry.json"
.\.venv\Scripts\python.exe tools/ror_reconstruction/review_wrap.py $cycle $before $after
```

Для нового прогона выберите свободное имя папки `$after`. Сборка сохраняет GLB после проверки 45 ключевых и 315 промежуточных поз с допуском 0,001 мм, включая переход последней фазы к первой. В `motion.json` записаны все измерения и ошибка замыкания цикла. Дополнительная проверка с `--substeps 15` измеряет этот клип каждую миллисекунду и сохраняет 675 поз в `motion-ms.json`. Для сравнения с прежним отчётом и для шкалы на видео используется одинаковый для обеих моделей допуск 0,1 мм. Номера фаз идут от 0 до 44. Кружки спереди отмечают проекции точек пересечения в объёме. Камеры 24, 20 и 28 совпадают с проверкой рук.

[Видео](../../assets/converted/reconstruction/villager-walk-wrap-clearance/wrap-comparison.mp4) · [Кадр](../../assets/converted/reconstruction/villager-walk-wrap-clearance/wrap-comparison.png) · [Сводка](baselines/villager_walk_wrap.json)

## Посадка заднего края повязки

В предыдущем экспорте левое бедро оттягивало подол назад. Этап использует обе предыдущие модели и облака точек, восстановленные из 32 ракурсов игры. Скрипт перераспределяет нагрузку между бёдрами и подбирает веса на всех 45 фазах с учётом заднего контура и изгиба ткани. В местах, где Blender обнаружил пересечения, он локально возвращает часть исходной привязки. Сетка, атлас, скелет и ключи остаются прежними. Повязка по-прежнему входит в общую сетку персонажа.

Ниже используются значения `$cycle`, `$before`, `$after`, `$blender` и `$validator` из предыдущего раздела. Задайте для `$drape` новую папку.

```powershell
$drape = 'assets/converted/reconstruction/villager-walk-drape'
$surfaces = '.tools/ror_reconstruction/rig-observations/surfaces.npz'
.\.venv\Scripts\python.exe tools/ror_reconstruction/fit_drape.py $before $after $surfaces $drape --blender $blender
& $blender --background --factory-startup --threads 4 --python-exit-code 1 --python tools/ror_reconstruction/audit_wrap_motion.py -- "$drape/villager-rig.glb" "$after/rendered/render.json" "$drape/motion-ms.json" --substeps 15 --require-clear
.\.venv\Scripts\python.exe tools/ror_reconstruction/audit_export.py "$drape/villager-rig.glb" "$drape/khronos.json" --validator $validator
& $blender --background --factory-startup --threads 4 --python-exit-code 1 --python tools/ror_reconstruction/render_rig.py -- $cycle $drape
& $blender --background --factory-startup --threads 4 --python-exit-code 1 --python tools/ror_reconstruction/audit_mesh.py -- $drape "$drape/geometry.json"
.\.venv\Scripts\python.exe tools/ror_reconstruction/review_drape.py $cycle $after $drape
```

Контур измеряется на 13 высотах от 0,55 до 0,85 м. Для каждого уровня берётся 99-й перцентиль координаты Y синих точек в полосе ±25 мм. Среднее абсолютное расхождение с игровой реконструкцией снизилось с 20,6 до 9,5 мм. В фазе 22 оно уменьшилось с 27,7 до 4,9 мм. Это оценка по силуэтам в масштабе модели. Проверка 675 поз с шагом в 1 мс не обнаружила сквозных пересечений. При объединении вершин с округлением до 1 мкм у обеих версий остаются два ребра с более чем двумя смежными гранями.

[Видео](../../assets/converted/reconstruction/villager-walk-drape/drape-comparison.mp4) · [Фаза 22](../../assets/converted/reconstruction/villager-walk-drape/drape-comparison.png) · [Сводка](baselines/villager_walk_drape.json)

## Следующий объект

Скопируйте пресет и задайте `--preset путь/к/объекту.json`. `--phase` выбирает другую фазу. Пресет описывает порядок ракурсов, размер холста, точку привязки, границы расчётного объёма в пикселях исходника и перевод в метры. Для другого объекта эти значения измеряются заново. Декодер покрывает использованный набор команд основного индексированного слоя DE 4.0X, в том числе в контейнере 4.2P. Для зданий, других форматов спрайтов и других анимаций параметры проверяются на их собственных кадрах.

## Сравнение с Pixal3D

Для воспроизводимого сравнения сохранены [штатный граф](comparison/pixal3d/stock.json), [граф с камерой 30°](comparison/pixal3d/game_camera_30.json) и [локальный узел камеры](comparison/pixal3d/custom_nodes/ror_game_camera/__init__.py). Оба графа проверены в ComfyUI 0.48.0. На тех же восьми направлениях среднее IoU составило 0,7527 и 0,8682 соответственно.

Входами обоих графов служат четыре PNG из `views/`. В папке `ComfyUI/input` назовите кадр `08.png` как `ror_villager_front.png`, `16.png` как `ror_villager_left.png`, `24.png` как `ror_villager_back.png` и `00.png` как `ror_villager_right.png`. Для второго графа поместите папку `ror_game_camera` в `ComfyUI/custom_nodes/`. Графы содержат имена весов и ссылки на модели. [Документация Pixal3D](https://docs.comfy.org/tutorials/3d/pixal3d)
