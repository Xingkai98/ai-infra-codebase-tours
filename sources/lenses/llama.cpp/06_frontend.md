# 前端与交互 — llama.cpp

> Lens：`ch12-frontend` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreview.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItem.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItemAudio.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItemImage.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItemPdf.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItemText.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItemUnavailable.svelte, ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreviewCurrentItem/ChatAttachmentsPreviewCurrentItemVideo.svelte…）

## 1. List every screen in the app

以下按聊天主流程列出源码中可见的整屏状态；同一个聊天 URL 下由状态切换的预览模式也按“屏”计算。URL 用 `/[id]` 表示带会话 id 的聊天路由，源码通过 `page.params.id` 读取它；错误、删除、空文件等小弹窗属于异常分支，不纳入主路径。聊天屏都是浏览器端渲染的 Svelte 组件树，数据主要来自 `serverStore`、`conversationsStore`、`chatStore` 等客户端 store。

**步骤 1 — 服务/模型加载屏（`/` 或 `/[id]`，Svelte 根组件 `<ServerLoadingSplash>`，由 `<ChatScreen>` 条件挂载）。** 首次打开应用时，用户先看到一个覆盖聊天区的加载画面，等待后端服务和模型就绪。此时还不能输入消息，页面只是把“正在准备聊天环境”这件事告诉用户。它是浏览器端渲染的等待态，数据来自 `serverStore.loading`；加载完成后才进入真正的聊天界面。

**步骤 2 — 新会话问候屏（`/`，Svelte 根组件 `<ChatScreen>`，内部渲染 `<ChatScreenGreeting>` 和居中的 `<ChatScreenForm>`）。** 从加载屏进入后，URL 停在新会话入口，页面多了一个空状态表单：中间是 “Hello there” 和一句开始提示，下面是输入框和上传入口。用户可以直接打字、录音（如果服务支持音频）或上传文件，然后按发送。发送成功后，这个居中表单会收起，页面切换到带会话 id 的消息流。

**步骤 3 — 会话消息屏（`/[id]`，Svelte 根组件 `<ChatScreen>`，内部渲染 `<ChatMessages>` 和底部 `<ChatScreenForm>`）。** 发送第一条消息后，URL 带上会话 id，页面从空状态换成消息列表：用户消息、正在流式返回的回复、滚动到底部按钮，以及手机端顶部的会话标题和工作目录。用户在这里继续追问、停止生成、上传新附件，或点击消息里的媒体缩略图。它是聊天产品的主工作区，所有后续附件预览都从这个屏上的缩略图打开。

**步骤 4 — 拖放文件覆盖屏（`/` 或 `/[id]`，Svelte 根组件 `<ChatScreenDragOverlay>`）。** 这是一个支线全屏状态：如果用户不是点上传按钮，而是把文件拖到窗口上，页面会盖上一层半透明遮罩，中间写着 “Attach a file / Drop your files here”。松手放下文件会回到聊天屏并开始上传，拖出窗口或取消则回到原来的新会话/会话屏。它不改变 URL，只是把“可以松手了”这个动作反馈放大到整屏。

**步骤 5 — 图片附件预览屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项为 `<ChatAttachmentsPreviewCurrentItemImage>`）。** 点击消息里的图片缩略图后，同一个 URL 上弹出深色全屏预览：顶部是文件名和大小，中间是尽量大的图片，左右有上一张/下一张，底部有缩略图条。用户可以关闭预览，或在多个附件之间切换。它不离开会话，只是把查看图片这件事放到一个临时覆盖层里。

**步骤 6 — PDF 页面预览屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项为 `<ChatAttachmentsPreviewCurrentItemPdf>`，`pdfViewMode = PAGES`）。** 若用户点的是 PDF 缩略图，预览弹窗默认进入页面模式：右上角有 `Text` / `Pages` 两个切换按钮，下面把 PDF 逐页转成图片显示，并标出 “Page 1 / Page 2…”。如果当前模型不支持视觉输入，页面还会出现 “Preview only” 提示，说明只有抽取出的文字会发给模型。转换中会显示 “Converting PDF to images...”，失败或没有页面时也会给出状态文字。

**步骤 7 — PDF 文本预览屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项仍为 `<ChatAttachmentsPreviewCurrentItemPdf>`，`pdfViewMode = TEXT`）。** 在 PDF 页面预览里点 `Text`，当前项不变，但内容从页面图切换成抽取出的文字，用代码/文本块展示，方便复制或检查模型会读到什么。用户再点 `Pages` 可以切回页面图。抽取过程中会显示 “Extracting PDF text...”，失败或没有文字时也有对应提示。

**步骤 8 — 文本/代码附件预览屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项为 `<ChatAttachmentsPreviewCurrentItemText>`）。** 如果附件是文本或代码文件，预览区会显示带语法高亮的只读内容，限高并可滚动，而不是图片或播放器。用户可以借此确认文件内容，再关闭预览或切换其他附件。它复用同一套顶部文件信息、左右导航和底部缩略图。

**步骤 9 — 音频附件预览屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项为 `<ChatAttachmentsPreviewCurrentItemAudio>`）。** 如果附件是音频或语音消息，预览区换成原生音频播放器，并显示语音消息标签或文件名。语音消息如果已有转录，会在播放器下方显示 transcript；还在转写时显示 “Transcribing...”。没有音频源时会退化为 “Audio preview not available”。

**步骤 10 — 视频附件预览屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项为 `<ChatAttachmentsPreviewCurrentItemVideo>`）。** 如果附件是视频，预览区换成原生视频播放器，带播放控件和文件名。没有视频源时显示 “Video preview not available”。用户仍然可以用左右箭头或底部缩略图切换附件，或关闭预览回到会话。

**步骤 11 — 不可预览文件屏（同一会话 URL，Svelte 根组件 `<DialogChatAttachmentsPreview>`，当前项为 `<ChatAttachmentsPreviewCurrentItemUnavailable>`）。** 当文件类型既不是图片、PDF、文本、音频，也不是视频时，预览器不会报错，而是显示一个通用文件图标和 “Preview not available for this file type”。用户仍能看到文件名、大小，并用导航或缩略图切走。它是附件预览的兜底屏，保证任何上传文件都有一个可见的落脚点。

```mermaid
stateDiagram-v2
    direction TB
    state "服务/模型加载屏" as Loading
    state "新会话问候屏" as NewChat
    state "会话消息屏" as Conversation
    state "拖放文件覆盖屏" as DragOverlay
    state "图片附件预览屏" as ImagePreview
    state "PDF 页面预览屏" as PdfPages
    state "PDF 文本预览屏" as PdfText
    state "文本/代码附件预览屏" as TextPreview
    state "音频附件预览屏" as AudioPreview
    state "视频附件预览屏" as VideoPreview
    state "不可预览文件屏" as UnavailablePreview

    [*] --> Loading: 打开应用
    Loading --> NewChat: 服务/模型就绪
    NewChat --> Conversation: 输入并发送
    NewChat --> DragOverlay: 拖入文件
    Conversation --> DragOverlay: 拖入文件
    DragOverlay --> NewChat: 离开/取消（空会话）
    DragOverlay --> Conversation: 放下文件（已有消息）

    Conversation --> ImagePreview: 点图片缩略图
    Conversation --> PdfPages: 点 PDF 缩略图
    Conversation --> TextPreview: 点文本附件
    Conversation --> AudioPreview: 点音频附件
    Conversation --> VideoPreview: 点视频附件
    Conversation --> UnavailablePreview: 点不可预览文件

    PdfPages --> PdfText: 点 Text
    PdfText --> PdfPages: 点 Pages

    ImagePreview --> Conversation: 关闭
    PdfPages --> Conversation: 关闭
    PdfText --> Conversation: 关闭
    TextPreview --> Conversation: 关闭
    AudioPreview --> Conversation: 关闭
    VideoPreview --> Conversation: 关闭
    UnavailablePreview --> Conversation: 关闭
```

预览屏之间还可以用左右箭头或底部缩略图互相切换；为避免连线过密，图中省略了这些横向切换边。

## 2. Open one screen and read the component tree

## 选中的屏幕：聊天主屏

我选 **聊天主屏**（`ChatScreen.svelte`）：它同时承载消息列表、底部输入区、移动端顶栏、拖拽上传遮罩、加载态和按需对话框，是输入里最“忙”的屏幕。附件预览只是它打开的一个对话框层。

### 1. 线框图：用户看到的区域

```text
[聊天主屏] (<ChatScreen>)
  [拖拽上传遮罩] (<ChatScreenDragOverlay>)        ← 拖文件时出现
  [服务器加载启动页] (<ServerLoadingSplash>)      ← 服务器未就绪时出现
  [聊天主区域] (<main role="main">)
    [移动端上下文仪表] (<ChatFormContextGauge>)   ← 手机上右上角
    [移动端顶栏] (<ChatScreenMobileHeader>)
      [会话标题]
      [工作目录按钮]
    [消息列表] (<ChatMessages>)
    [聊天输入区] (<ChatScreenForm>)
      [输入框 / 附件 / 发送或停止] (<ChatForm>)
    [对话框 / 提示层] (<ChatScreenDialogsAndAlerts>)  ← 按需出现
      [删除 / 错误 / 空文件 / 附件预览等对话框]
```

### 2. 组件树：同样的嵌套，换成组件名和文件路径

- `<ChatScreen>` (`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreen.svelte`)
  - `<ChatScreenDragOverlay>` (`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreenDragOverlay.svelte`)
  - `<ServerLoadingSplash>` (`#lib/components/app/index.ts` 导出；输入未给源文件)
  - `<main role="main">`（DOM 容器）
    - `<ChatFormContextGauge>` (`#lib/components/app/index.ts` 导出；输入未给源文件)
    - `<ChatScreenMobileHeader>` (`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreenMobileHeader.svelte`)
    - `<ChatMessages>` (`#lib/components/app/index.ts` 导出；输入未给源文件)
    - `<ChatScreenForm>` (`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreenForm.svelte`)
      - `<ChatForm>` (`#lib/components/app/index.ts` 导出；输入未给源文件)
    - `<ChatScreenDialogsAndAlerts>` (`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreenDialogsAndAlerts.svelte`)
      - `<DialogFileUploadError>` / `<DialogConversationDelete>` / `<DialogEmptyFileAlert>` / `<DialogChatError>` / `<DialogChatAttachmentsPreview>`（均由 `#lib/components/app/index.ts` 导出）
      - `<ChatAttachmentsPreview>` (`ui/apps/chat/src/lib/components/app/chat/ChatAttachments/ChatAttachmentsPreview/ChatAttachmentsPreview.svelte`)

### 3. 根组件的 JSX 形状摘录

源文件是 Svelte；下面用等价 JSX 形状摘录，方便和线框图、组件树对照。`{...}` 表示条件渲染或传参。

```jsx
<>
  {dragAndDrop.isDragOver && <ChatScreenDragOverlay />}

  {isServerLoading ? (
    <ServerLoadingSplash />
  ) : (
    <div className="chat-screen flex grow flex-col ..." role="main">
      {deviceStore.isMobile && showContextGauge.current && (
        <ChatFormContextGauge corner />
      )}

      {deviceStore.isMobile && page.params.id && (
        <ChatScreenMobileHeader onWorkingDirectoryClick={...} />
      )}

      {!isEmpty && (
        <ChatMessages
          messages={conversationsStore.activeMessages}
          onMessagesReady={handleMessagesReady}
        />
      )}

      <div ref={stickPin} aria-hidden="true" className="stick-to-bottom-pin" />

      <div ref={formWrapper} className="group/chat-form-host ...">
        <ChatScreenForm
          uploadedFiles={fileUpload.uploadedFiles}
          onSend={handleSendMessage}
          onStop={...}
        />
      </div>

      {/* 对话框 / 提示层按需渲染 */}
      <ChatScreenDialogsAndAlerts ... />
    </div>
  )}
</>
```

这段缩进和线框图是对齐的：最外层条件分支对应“拖拽遮罩 / 加载页”；`<div role="main">` 是聊天主区域；里面按顺序放入移动端仪表、移动端顶栏、消息列表、输入区和按需对话框层。

**Takeaway：** 屏幕上“消息区在上、输入区贴底、临时浮层覆盖”的布局，直接就是一棵组件树：父组件负责摆放区域，子组件各自负责一块可见内容，状态只决定哪些子组件出现。这种组织方式叫 **组件组合 + 条件渲染**。

## 3. Trace one click through the five trigger kinds

我选的核心动作是：**在聊天里发送一条消息（可带附件）**。下面把同一次发送拆成五个触发点，从打开会话一直追到输入框归位、消息出现。

**第 1 步 — 路由变化（route change）：打开一个会话**  
用户先在侧栏点一个已有会话，地址变成 `/chat/:id`；之前是列表或另一个会话，之后 `ChatScreen` 显示这个会话的消息和输入框。这次点击在框架层被识别为路由变化，触发 `onNavigate((navigation) => { ... })`（`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreen.svelte`），它清空 `lastScrolledConversationId`，并在有 `params.id` 时调用 `disableScrollHandling()`。SvelteKit 接管导航，页面组件不会整个重建，而是让同一个 `ChatScreen` 继续存活并自己管理滚动位置。这样后续发送消息时，消息列表和输入框已经在正确的会话上下文里。

**第 2 步 — 点击（click）：按下发送键**  
用户在输入框里写好“总结这个 PDF”，然后点纸飞机按钮；点之前草稿还在输入框里，点下去后浏览器开始提交表单，但 `handleSubmit` 还没执行完。关键是 `ChatScreenForm.svelte` 把 `onSubmit={handleSubmit}` 传给 `ChatForm`（`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreenForm.svelte`），发送按钮在这个表单里充当 submit 按钮。浏览器先派发 click，再派发 form 的 submit，这就是同一次物理点击在组件树里变成两个触发点。Svelte 负责把子组件的回调挂到对应 DOM 事件上。

**第 3 步 — 表单提交（form submit）：清空输入框并把消息交给上层**  
submit 事件进入 `handleSubmit`；它先检查消息/附件和模型是否就绪，然后快照 `messageToSend`、`filesToSend`，立刻执行 `message = ''`、`uploadedFiles = []`、`clearDraft()`。用户看到输入框和附件条清空，随后 `await onSend?.(messageToSend, filesToSend)` 把内容交给 `ChatScreen`。代码在 `ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreenForm.svelte`；如果发送失败，下面会把草稿恢复并重新展开输入框。Svelte 5 的 `$state` 赋值会让读取这些变量的模板重新渲染。

**第 4 步 — 查询结果落地（query result landing）：附件处理完成，回复进入会话**  
`ChatScreen.svelte` 的 `sendMessage` 先 `await parseFilesToMessageExtras(...)` 把附件转成消息附加数据，再 `await chatStore.sendMessage(message, result?.extras)`（`ui/apps/chat/src/lib/components/app/chat/ChatScreen/ChatScreen.svelte`）。之前用户只看到空输入框；异步结果落地后，`conversationsStore.activeMessages` 里出现用户消息，随后助手的流式文本也追加进来。这里没有 React Query 或 Next.js，异步状态由 Svelte store/`chatStore` 承载，读取 store 的组件会自动失效并重绘。对用户来说，就是消息气泡出现、回复开始逐字长出来。

**第 5 步 — 副作用触发（effect firing）：输入框从中间落到底部，界面完成切换**  
首条消息让 `isEmpty` 从 true 变 false；`ChatScreen.svelte` 的 `$effect(() => { if (isEmpty !== isFormCentered) untrack(() => void moveForm()); });` 监听到这个变化并启动 `moveForm()`。用户之前看到居中的“Hello there”和输入框；之后问候语淡出，输入框淡出再淡入到底部，消息列表占据主区域。`moveForm()` 内部用 `formWrapper.animate(...)` 播放 Web Animations API 动画，Svelte 的 `$effect` 只负责在依赖变化时触发它。这样最终 UI 变化不是点击直接改的，而是由响应式状态变化后的 effect 完成。

**这条 trace 揭示了什么**  
这条链路说明它不是按页面拆逻辑，而是把一个长生命周期的 `ChatScreen` 当作壳：路由只换上下文，事件从叶子组件向上冒到表单和 `ChatScreen`，异步结果回到 store，最后 effect 负责滚动、动画等收尾。组件树里大量预览子组件是纯展示，真正的状态和副作用集中在容器和 store，所以 UI 更新可以追踪为“用户事件 → 状态写入 → 派生值变化 → effect/渲染”。SvelteKit 负责路由，Svelte 5 的 runes 和 store 负责把这条链自动串起来。
