# Rise of Rome

Стратегия в реальном времени на Godot 4.7.2. Игровая логика находится в [prototype](prototype), нативные расчёты движения и формаций — в [native/ror_pathfinding](native/ror_pathfinding).

[![Проверки игры](https://github.com/flassfess-dot/rise-of-rome/actions/workflows/godot-tests.yml/badge.svg?branch=master)](https://github.com/flassfess-dot/rise-of-rome/actions/workflows/godot-tests.yml)

## Разработка на Windows

- [Импорт ресурсов](tools/import-assets.ps1) читает локальную установку оригинальной Rise of Rome. Путь к игре задаётся параметром `-GamePath`. [Описание данных и кэша](doc/ror-modern/README.md).
- [Подготовка полного набора ресурсов](tools/ror-repack-resources.ps1) собирает ресурсы для релиза. [Сборка Windows Release](tools/ror-full-build.ps1) поддерживает `-VerifyStartup` для проверки запуска, сохранения и загрузки матча.
- [Запуск собранной игры](tools/run-game.ps1) использует текущий локальный релиз. [Тесты игры](tools/ror-run-tests.ps1) запускаются отдельно.
- [Реконструкция 3D из игровых ракурсов](tools/ror_reconstruction/README.md) собирает текстурированный GLB из локальных спрайтов AoE DE.

## Формат данных и лицензии

[Локальный Python-парсер](tools/ror_import/ror_dat) читает `data2/empires.dat`. Схемы формата основаны на работе авторов openage и содержат изменения проекта для RoR. [Происхождение кода](tools/ror_import/ror_dat/README.md) и [условия лицензии](copying.md).
