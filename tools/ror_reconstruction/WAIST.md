# Отдельная стойка возницы

Открыть `experiments/driver_v1142/chariots/index.html`. Вариант `thread_v1140` хранится отдельно от каталога `combined1068`. На D24 видны обе ноги. Кнопки ◇24 и ◇00 показывают загрузку раздельных GLB. В GLB один цикл ходьбы занимает 1,2 с, в видео с увеличением он растянут до 3 с. Остальные действия здесь служат для анализа.

## Что давало эффект слипания

До этой правки сетки уже разделялись, но нижняя часть человека двигалась целиком за костью Detail.Frame. Проверять только связность меша недостаточно. Стоит проверить ещё веса, относительное движение таза и ступней, а также цвет одежды за поручнем. Крашеный борт у лучника по-прежнему закрывает часть просвета. Это отдельная задача для геометрии кузова.

У всех трёх добавлены восемь костей. Driver.Support и Detail.Frame имеют общего родителя и независимые каналы с одинаковым движением опоры. Таз следует за поясом. Две цепочки бедра, голени и стопы решают обратную кинематику с сохранением длин и направления сгиба. Амплитуда составляет 99%, 99% и 90% измеренного смещения соответственно. Общих костей с ненулевыми весами человека и повозки нет. Положение 40 вершин подошв сохранено у каждого. Поза скрытой за бортом ноги остаётся оценкой.

## Источники и проверка

Прочитаны все 45 локальных листов SLP трёх юнитов, включая ходьбу, ожидание, атаку, падение и неподвижный финал, в трёх размерах. Это 52 128 изображений с повторами. На максимальном размере все 96 финальных видов совпадают с последним кадром падения. Младшие размеры использованы для сверки. Дополнительный цвет из действий ×4 учитывается только после локальной регистрации и проверки видимости и сходства. В ходьбе 4 651 565 прямых наблюдений. Анимации разных действий нельзя совмещать по номеру фазы.

Для оценки движения пояса отложены D02, 06, 10, 14, 18, 22, 26 и 30. Для каждой видимой в первой фазе контрольной точки из GLB вычисляется смещение её проекции относительно первой фазы. Замеряется средняя абсолютная разница цвета в исходных спрайтах вдоль предсказанной траектории. Это косвенная проверка движения, чувствительная к тени и перекрытиям. Силуэт и текстуру подгоняли по всем 32 ракурсам. Для них независимой проверки нет.

| Юнит | Движение пояса, RGB | Фазы лучше | Синие точки ниже пояса | IoU всего юнита | RGB кадра | RGB перехода |
|---|---|---|---|---|---|---|
| Лучник | 13,89 → 11,89 | 42 из 45 | 1 057 → 60 | 94,811% | 18,96 → 19,03 | 9,78 → 9,74 |
| Обычная | 14,76 → 10,84 | 44 из 45 | 2 080 → 196 | 96,709% | 18,43 → 18,55 | 8,98 → 9,03 |
| Серпоносная | 14,06 → 11,05 | 42 из 45 | 1 010 → 209 | 96,551% | 20,93 → 20,95 | 11,02 → 10,85 |

Синие точки измерены на последнем атласе после балансировки по критерию B − R > 18 ниже пояса с отступом 3 единицы. В поле fabric сохранена диагностика предыдущего этапа до балансировки. Ошибка RGB всего кадра немного выросла на всех трёх моделях. Для серпоносной среднее IoU снизилось на 0,00010 процентного пункта. Эти модели предназначены для оценки стойки и не заменяют автоматически основной набор.

Проверены 5 760 моментов на модель с учётом шва цикла. Blender проверил 720 положений на модель и ещё 8, 5 и 100 спорных моментов соответственно. Подтверждённых пересечений на этих выборках нет. Непрерывная гарантия между отсчётами из этого не следует. Страница содержит 3 видео по 12 глав и 18 листов источников. В 36 контрольных кадрах сравнили декодированный MP4 и эталонный PNG, максимальная средняя ошибка 2,23 на шкале 0–255.

## Воспроизведение

Запуск из каталога инструментов тем же Python с CUDA, Blender, ffmpeg и валидатором glTF. Для повторного прогона задать свежие имена выходных каталогов во всех командах. Ранние версии исходных моделей и каталог действий остаются неизменными.

```powershell
python -B refine_waist_sources.py actions_v910 samples_v1128 chariot_archer
python -B refine_waist_sources.py actions_v910 samples_v1128 chariot
python -B refine_waist_sources.py actions_v910 samples_v1128 scythed_chariot
python -B refine_waist_track.py patina_v1118 samples_v1128 girdle_v1132 chariot_archer chariot
python -B refine_waist_track.py lining_v1013 samples_v1128 girdle_v1132 scythed_chariot
python -B refine_waist_fit.py patina_v1118 girdle_v1132 poised_v1134 chariot_archer --amount .99
python -B refine_waist_fit.py patina_v1118 girdle_v1132 poised_v1134 chariot --amount .99
python -B refine_waist_fit.py lining_v1013 girdle_v1132 poised_v1134 scythed_chariot --amount .9
python -B refine_waist_verify.py poised_v1134 verify_v1135 chariot_archer chariot scythed_chariot
python -B refine_waist_rays.py samples_v1128 poised_v1134 fabric_v1135 chariot_archer chariot scythed_chariot
python -B refine_waist_cloth.py poised_v1134 fabric_v1135 weave_v1137 chariot_archer chariot scythed_chariot
python -B refine_waist_bundle.py build poised_v1134 weave_v1137 aboard_v1138 chariot_archer chariot scythed_chariot
python -B refine_cart_temporal.py aboard_v1138 thread_v1140 --unit chariot_archer --weight .20 --limit 36 --driver
python -B refine_cart_temporal.py aboard_v1138 thread_v1140 --unit chariot --weight .20 --limit 36 --driver
python -B refine_cart_temporal.py aboard_v1138 thread_v1140 --unit scythed_chariot --weight .20 --limit 36 --driver
python -B refine_waist_bundle.py seal poised_v1134 verify_v1135 thread_v1140 chariot_archer chariot scythed_chariot
python -B refine_waist_movie.py thread_v1140 stance_v1140 chariot_archer chariot scythed_chariot
python -B refine_waist_motion.py samples_v1128 girdle_v1132 thread_v1140 measure_v1141 chariot_archer chariot scythed_chariot
python -B refine_waist_page.py samples_v1128 thread_v1140 stance_v1140 measure_v1141 driver_v1142
```