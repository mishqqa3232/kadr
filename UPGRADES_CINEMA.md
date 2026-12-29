# Kadr Cinema+ & AI-Avatar Arsenal — полный справочник обновлений

Этот документ фиксирует все новые подсистемы, добавленные в движок `kadr` (ветка `ae-arsenal-upgrades`), чтобы **100% задач киношного моушна, ИИ-аватаров, 3D/2.5D-композитинга, оптики, физики и пространственного звука** решались нативно в одном YAML-документе без внешних костылей.

- **100% паритет CPU и GPU (`Renderer` == `GpuRenderer`, расхождение `0.000%–0.006%`).**
- **Кроссплатформенность Windows (NVIDIA DX12/Vulkan/NVENC + DirectML) и macOS (Apple Silicon Metal + Vision):** все новые GPU-эффекты работают через динамически компилируемые WGSL-ядра (`kadr/shaders/_*.wgsl`) без необходимости ручной пересборки `kadr_core`.
- **Детерминизм при произвольном доступе к кадрам (`0.0` рассинхрона):** физические симуляции (`chains`, `physics`, `camera` Steadicam / Rack Focus) используют фиксированный шаг `120 Гц` со снимками состояния (`checkpoints`), поэтому параллельный рендер `--jobs N`, предпросмотр `kadr frame` и `kadr serve` дают бит-в-бит одинаковый кадр.

---

## 1. Механика движения, 2-костная IK и шина событий (P0)

### 1.1. Вершинный смаз движения `puppet` (`film.motion_blur`)
При включённом `film.motion_blur: true` слой `type: puppet` измеряет истинный экранный пробег деформированных вершин сетки по 8 подкадрам затвора (`180°`):
- быстрый взмах руки или манжеты получает гладкий киношный motion blur;
- неподвижное лицо и корпус на том же самом слое остаются бритвенно-резкими;
- когда все булавки стоят на месте, текстура кэшируется в VRAM без лишних перерисовок.

### 1.2. Аналитическая двухкостная IK и удержание контакта (`ik:` в `type: puppet`)
Больше не нужно считать углы и тригонометрию дуги вручную:
```yaml
layers:
  - id: avatar
    type: puppet
    src: misha.png
    pins:
      shoulder: {at: [250, 175]}
      elbow:    {at: [310, 235]}
      wrist:    {at: [365, 295]}
      head:     {at: [220, 95]}
      hip:      {at: [220, 470]}
    ik:
      arm_r:
        pins: [shoulder, elbow, wrist]
        tip: [385, 310]                          # кончик пальца/ладони в px исходника
        bend: auto                               # cw | ccw | auto (без перескока локтя)
        limits: {shoulder: [-150, 150], elbow: [4, 165]}
        target: {layer: glass_btn, anchor: [0.5, 0.3], offset: [0, 0]}
        hold: [[0.35, 1.40]]                     # интервалы точного удержания цели (<= 1 px на 1080p)
        blend: 0.12                              # плавный вход/выход в секундах
```
- **Экранные координаты булавок и точек любого слоя в формулах:**
  - `layer("avatar").pin("wrist")` → `[x, y]` булавки в экранных `px` (с учётом IK, `chains`, `parent`, `scale`, 3D-поворота и 2.5D-камеры);
  - `layer("glass_btn").point(40, 20)` → `[x, y]` локальной точки слоя в экранных `px`.
- Если цель дальше длины вытянутой руки, IK аккуратно тянется по прямой на максимальном вылете, а `kadr check` пишет предупреждение с точным недобором в `px`.

### 1.3. Единые события контакта и удара (`film.events`, `event:`, `impulse()`)
Одно событие связывает касание объектов, тряску камеры, вспышку света, раскол стекла, смену позы и пик звукового удара:
```yaml
film:
  events:
    press: 0.45                                  # явная секунда, word:слово или beat:N
    smash:
      collide: [spark_orb, glass_card]           # авто-поиск первого касания траекторий (подкадровый CCD!)
      mode: box                                  # box | center
      occurrence: 1
      between: [0.0, 2.0]
      layers: [spark_orb, glass_card, cam]
```
- **Тайминги в любом месте документа:** `"event:smash"`, `"event:smash + 2f"`, `"event:smash - 0.04"`, `"event:press + 6f"`.
- **Физическая затухающая отдача в формулах:** `impulse("smash", amp=24, freq=2.2, decay=6.5)` (работает и со скаляром, и с вектором `[dx, dy]`).
- **Авто-подгон пика SFX:** `peak_at: "event:smash"` в `film.audio` находит самый громкий пик аудиофайла и ставит его ровно в кадр удара.
- **Умный `kadr check`:** резкий отскок участников внутри окна события не считается браком («рывок»), но случайный излом ключей вне события по-прежнему ловится.

---

## 2. ИИ-Аватар без «желе», живое лицо, общий 3D/2.5D-свет и пробой рамки (P1)

### 2.1. Жёсткие зоны без деформации (`rigid:`)
Полностью убирает «резиновое лицо» и тянущийся воротник при махах руками в `type: puppet` (евклидова проекция Прокруста: только чистый поворот и сдвиг, `0.00%` растяжения рёбер):
```yaml
rigid:
  head:  {pin: head, radius: 90, feather: 22}
  hand:  {pin: wrist, radius: 36, feather: 12}
  torso: {box: [145, 215, 315, 585], feather: 18}   # или poly: [[x, y], ...]
```

### 2.2. Суставное отделение рук с авто-заплаткой корпуса (`limbs:`)
Отделяет руку, лежащую поверх пиджака/груди на одном PNG-исходнике, вешает её на круговой шарнир `overlap` в плече и **автоматически дорисовывает текстуру одежды под поднятой рукой** (4-уровневый пирамидальный гармонический инпейнтинг):
```yaml
limbs:
  arm_r:
    pins: [shoulder, elbow, wrist]               # или box / poly / d (SVG-контур)
    pivot: shoulder
    width: 44
    overlap: 20
    inpaint: true
```

### 2.3. Вторичная физика цепочек, манжет, волос и бейджей (`chains:`)
Детерминированный PBD-солвер 2-го порядка (`120 Гц`) с сохранением длины звеньев, ограничением угла излома и отталкиванием от капсул/дисков тела:
```yaml
chains:
  cuff:
    pins: [wrist, cuff_mid, cuff_tip]            # корень wrist остаётся на 100% привязан к IK!
    stiffness: 85
    damping: 4.5
    gravity: [0, 240]
    bend_limit: 42
    collide:
      - {pin: chest, radius: 82}
```

### 2.4. Живое 2D-лицо, опережающий взгляд, авто-веки и виземы речи (`face:` + `takes:`)
```yaml
film:
  words: words.json
  poses:
    misha:
      from: avatar                               # готовые каналы: lid, lx, ly, up, worry, smile, open, hy, hp, hr
      keys:
        - [0.0, 0.0, {smile: 0.25}]
        - ["event:smash", 0.10, {smile: 0.85, up: 0.6}]

layers:
  - id: avatar
    type: puppet
    src: pose_neutral.png
    takes:                                       # бесшовная смена сгенерированных поз с микро-импульсом
      - {at: 0.0, src: pose_neutral.png}
      - {at: "event:smash", src: pose_point.png, transition: 0.08, push: [14, -6]}
    face:
      pose: misha
      voice: voice                               # id дорожки или роль из film.audio
      skin: auto                                 # сам берёт тон кожи вокруг глаз для век при моргании
      blink_every: 3.6
      look_at:
        layer: spark_orb                         # зрачки переводятся за 0.02 с, голова плавно догоняет за 0.18 с!
        max_eye: 6.5
        max_head: 14.0
        eye_lag: 0.02
        head_lag: 0.18
      eyes:
        - {at: [204, 113], r: [11, 8], pupil_color: "#12161f"}
        - {at: [256, 113], r: [11, 8], pupil_color: "#12161f"}
      mouth:
        at: [230, 156]
        size: [34, 20]                           # авто-виземы M/A/O/E/F/C/rest по русским/англ. словам film.words!
        sprites: {rest: m_rest.png, A: m_a.png, O: m_o.png}   # опционально: свои PNG-спрайты рта
```

### 2.5. Единый свет 3D + 2.5D (`film.lights` + WGSL `relight` + `use_film_lights`)
Один источник в `film.lights` одновременно освещает 3D-сцену и рисует физический локальный рельефный свет с затенением на 2D-аватаре и карточках:
```yaml
film:
  lights:
    orb_glow:
      layer: spark_orb                           # или at: [540, 960]
      z: 140
      color: "#22ff9c"
      intensity: "=1.0 + 1.8 * impulse('smash', 1.0, 1.8, 5.0)"
      radius: 460
```
- На 2D-слое / `puppet`: `effects: [{type: relight, light: orb_glow, bump: 26, bevel: 20, specular: 0.35, occlusion: 0.45}]` (опционально `map: depth_layer` с картой глубины `kadr depth`).
- На `type: scene3d`: `use_film_lights: true` (или список `[orb_glow]`).

### 2.6. Пробой 3D-рамки (`popout:`) и баллистические параболы (`arc`, `bounces`)
- **3D-портал в 1 строку:** `popout: {frame: phone_card, side: top, split: 0.45, feather: 4.0}` — нижняя часть персонажа аккуратно обрезана наклонённой в 3D карточкой `phone_card` (сама карточка остаётся видимой!), а голова и плечи выше линии `split` вырываются наружу поверх рамки.
- **Параболы и физические отскоки прямо в ключах:**
  ```yaml
  position:
    0.20: [220, 900]
    1.15: [820, 1240]
    arc: 210                                     # высота навесной параболы вверх в px (или вектор [dx, dy])
    bounces: 2                                   # 2 затухающих отскока после приземления
    bounce_decay: 0.45
  ```
  В формулах доступна функция `=ballistic(t, 0.20, [220, 900], 1.15, [820, 1240], 210, 2, 0.45)`.

---

## 3. Кино-оптика, линейный HDR-свет, 3D-окклюзия, физика/осколки и звук (P2 & Cinema+)

### 3.1. Линейный свет затвора и плёночный мастер-выход (`color_space: linear_filmic`)
```yaml
film:
  color_space: linear_filmic                     # srgb (по умолч.) | linear | linear_filmic
  filmic:                                        # при linear_filmic включается автоматически, можно тонко подстроить:
    exposure: 1.0
    contrast: 1.05                               # S-кривая вокруг mid-grey 0.18
    rolloff: 0.85                                # мягкое киношное плечо пересветов без выжженного клиппинга
    saturation: 1.02
```
- Весь композитинг прозрачностей, свечений и накопление подкадров `motion_blur` выполняются в физическом линейном свете фотонов: смазанные блики и искры в **2.5–3.5× ярче и чище**, чем в `srgb`, без грязно-серых полупрозрачных каёмок.

### 3.2. Толстое фасочное стекло с хроматической дисперсией (`crystal_glass`)
Настоящая оптика преломления живого фона (`map: backdrop`) через объёмную фаску слоя с расщеплением спектра Коши R/G/B и живым бликом Френеля от `film.lights`:
```yaml
effects:
  - type: crystal_glass
    map: backdrop
    light: orb_glow                              # блик фаски следит за позицией, цветом и яркостью источника!
    refract: 28
    ior: 1.54
    bevel: 38
    dispersion: 0.50                             # призматическое R/G/B расщепление на изогнутых гранях
    roughness: 3.0                               # 0 = хрустальная линза, 3..12 = сатиновое микро-стекло
    tint: "#e8fff6"
    tint_amount: 0.08
    shine: 0.75
```

### 3.3. Операторская камера Steadicam, Rack Focus и анаморфотное боке (`type: camera`)
```yaml
layers:
  - id: cam
    type: camera
    zoom: 1000
    target: {layer: avatar, pin: head, offset: [-540, -960]}
    deadzone: [55, 40]                           # зона покоя (px): камера не дрожит от мелких жестов спикера
    max_speed: 450                               # мягкий операторский предел скорости панорамы (px/с)
    max_accel: 1600                              # плавный разгон и торможение без рывка (px/с²)
    focus_target:                                # расписание перевода фокуса между слоями или глубинами Z
      0.0: bg_sparks
      0.45: avatar
      1.80: glass_card
    focus_lag: 0.18                              # живая задержка фокусировщика (критически демпфированная пружина)
    breathing: 0.04                              # оптическое «дыхание» фокусного расстояния при переводе резкости
    aperture: 32
    bokeh:                                       # физическое дисковое/анаморфотное боке вместо плоского Гаусса
      anamorphic: 1.65                           # >1 вытягивает блики в классические вертикальные кино-овалы
      highlights: 2.2                            # раздувает яркие блики в линейном свете
      threshold: 0.58
```

### 3.4. Единая глубина 3D и 2D (`occlude_by`) и ловец 3D-теней (`shadow_catcher`) в `scene3d`
Больше не нужно дублировать 3D-сцену на два слоя «задний» и «передний»:
```yaml
layers:
  - id: orbit3d
    type: scene3d
    size: [960, 820]
    position: [540, 960]
    occlude_by: {layer: avatar, depth: 0.0}      # 3D-объекты ближе фокуса перекрывают аватар, дальше — прячутся за него!
    use_film_lights: true
    scene:
      camera: {position: [0, 0.4, 5.2], look_at: [0, 0, 0], fov: 40}
      lights:
        - {type: spot, position: [0, 5, 2], look_at: [0, 0, 0], intensity: 45, angle: 50, shadow: true}
        - {type: sky, intensity: 0.4}
      nodes:
        - {id: ring, shape: torus, radius: 1.4, tube: 0.15, rotation: [-68, 20, 0], color: "#22ff9c", cast: true}
        - {id: floor, shape: plane, size: [8, 8], rotation: [-90, 0, 0], shadow_catcher: true, shadow_opacity: 0.8}
```
- `shadow_catcher: true` делает саму 3D-плоскость полностью прозрачной (`alpha = 0` вне тени) и оставляет только мягкую физическую PCF-тень от 3D-предметов поверх живого 2D-фона или аватара.

### 3.5. Твёрдая 2D-физика слоёв (`physics:`) и 3D-раскол Вороного (`shatter:`)
- **Твёрдые тела OBB с отскоком, трением и вращением от рычага удара (`physics:` на любом слое):**
  ```yaml
  layers:
    - id: ramp
      type: shape
      shape: rect
      anchor: center
      size: [640, 32]
      rotation: 16
      position: [540, 1480]
      physics: {body: static, bounce: 0.6, friction: 0.45}

    - id: badge
      type: image
      src: badge.png
      position: [440, 420]
      physics:
        body: dynamic
        mass: 1.2
        velocity: [120, 0]
        angular_velocity: -25
        gravity: [0, 1500]
        bounce: 0.62
        friction: 0.45
        drag: 0.05
  ```
- **Точечный 3D-раскол Вороного с живой текстурой и объёмной гранью (`shatter:` на любом слое):**
  ```yaml
  shatter:
    at: "event:smash"                            # до этого момента слой 100% целый и бесплатный
    point: spark_orb                             # id слоя-снаряда (сам берёт точку удара!) или [0.5, 0.5]
    space: auto                                  # auto | uv | layer | world
    pieces: 28                                   # мелкие осколки гуще вокруг точки удара, крупные по краям
    impulse: 680
    gravity: [0, 1350]
    spin: 260
    tumble: 3.4                                  # 3D-кувырок осколков в пространстве с бликом боковой толщины!
    depth: 8                                     # толщина экструдированной 3D-фаски каждого осколка в px
    seed: 11
  ```
  > **Топ-комбо:** если на том же слое висит `effects: [{type: crystal_glass, map: backdrop}]`, после удара `crystal_glass` продолжает преломлять живой фон с дисперсией **сквозь каждый разлетающийся 3D-осколок стекла**!

### 3.6. Пространственный кино-звук (`pan_to`, `room`, `film.foley`)
```yaml
film:
  room: tight_studio                             # tight_studio | small_booth | cinema_hall | {preset, mix, decay}
  foley:                                         # процедурный аэродинамический свист от реальной скорости слоя / руки puppet!
    - layer: spark_orb
      kind: whoosh                               # whoosh (воздушный мах) | cloth (шорох рукава/одежды)
      volume: -14
      min_speed: 380
      pan: true
  audio:
    - src: hit_glass.wav
      role: fx
      peak_at: "event:smash"
      pan_to: glass_card                         # equal-power стерео-панорама сама ведёт звук за X-координатой слоя!
      room: {preset: tight_studio, mix: 0.14, decay: 0.26}
```
- `film.room` по умолчанию аккуратно сажает `voice` и `fx` в единое студийное стерео-пространство (ранние отражения стен + бархатный хвост), не размывая шину `music` (для отдельной дорожки можно выключить `room: false`).
- `film.foley` молчит (`0.0`), когда слой стоит или движется медленнее `min_speed`, а на резких перелётах карточек или взмахах руки `puppet` сам генерирует частотно-модулированный свист и ведёт его по панораме `L ↔ R`.

---

## 4. Запрещённые костыли → 100% нативный Kadr

| Старый костыль (ЗАПРЕЩЕНО) | Нативное решение в Kadr (ИСПОЛЬЗОВАТЬ ВСЕГДА) |
|---|---|
| Считать тригонометрию руки/локтя формулами `acos`/`atan2` | `ik:` в `type: puppet` (`target`, `hold`, `bend`, `limits`) + `layer("id").pin("wrist")` |
| Терпеть «резиновое лицо» в `puppet` или резать персонажа на 10 ручных PNG-слоёв с заплатками | `type: puppet` с `rigid:` (0% желе) + `limbs:` (`inpaint: true`) + `chains:` + `face:` + `takes:` |
| Подгонять секунды удара, тряски, вспышки и звука вручную в 5 местах | `film.events` (`at` или `collide`) + `"event:имя±Nf"` + `impulse("имя")` + `peak_at: "event:имя"` |
| Дублировать слой персонажа и маску, чтобы голова вылезла за рамку карточки | `popout: {frame: card, side: top, split: 0.45}` |
| Дублировать `scene3d` на два слоя, чтобы 3D-кольцо облетело вокруг 2D-аватара | `occlude_by: {layer: avatar, depth: 0}` + `shadow_catcher: true` внутри одного `scene3d` |
| Имитировать стекло простым `blur` + белой рамкой | `effects: [{type: crystal_glass, map: backdrop, light: ...}]` |
| Красить блик на аватаре плоским кругом `gradient` поверх него | `film.lights` + `effects: [{type: relight, light: ...}]` + `use_film_lights: true` |
| Писать формулы отскоков и разлёта осколков из десятков `shape`-слоёв | `arc` + `bounces` в ключах, `physics: {body: dynamic | static}` и `shatter: {at: "event:..."}` |
| Оставлять плоский моно-звук и вручную искать/двигать каждый мелкий whoosh | `pan_to: layer_id`, `film.room: tight_studio` и `film.foley: [{layer: ..., kind: whoosh}]` |
| Рендерить динамику со вспышками и смазом в `srgb` | `film.color_space: linear_filmic` + `film.motion_blur: true` |
