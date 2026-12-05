# 前端与交互 — Ollama

> Lens：`ch12-frontend` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（app/ui/app/src/components/AppSidebar.tsx, app/ui/app/src/components/Chat.tsx, app/ui/app/src/components/ChatForm.tsx, app/ui/app/src/components/ChatIcon.tsx, app/ui/app/src/components/ChatSidebar.tsx, app/ui/app/src/components/ClaudeDesktopModelsSettings.interaction.test.tsx, app/ui/app/src/components/ClaudeDesktopModelsSettings.test.tsx, app/ui/app/src/components/ClaudeDesktopModelsSettings.tsx…）

## 1. List every screen in the app

下面按 Ollama 的核心聊天流程走：从空白新对话到具体会话。侧边栏里的 Apps、Settings 是平行入口，不属于这条首次聊天路径。

**Screen 1 — 新建对话（`/`，内部路由 `/c/new`；root `<Chat>` 的新建分支，核心子组件 `<ChatForm>`）。** 首次打开应用，用户看到的是一块居中的输入区，而不是消息列表；上面有模型选择器，下面有多行输入框，以及附件、联网搜索、思考开关和发送按钮。这个页面是浏览器端渲染的 React 单页应用，模型和健康状态由 `useSelectedModel`、`useHealth` 等 hook 取。输入第一条消息并提交后，`useSendMessage` 会创建聊天；收到 `chat_created` 事件时，路由跳到 `/c/$chatId`。此时还没有历史消息，侧边栏只负责导航和最近聊天入口。

**Screen 2 — 对话进行中（`/c/$chatId`；root `<Chat>` 的已有会话分支，核心子组件 `<MessageList>` 和固定在底部的 `<ChatForm>`）。** 发送成功后，页面变成完整会话：上方是可滚动的消息列表，用户消息和助手回复依次出现；下方输入框固定住，继续发消息不会丢失上下文。浏览器端通过 `useChat` 查询会话，`useIsStreaming` 控制“一边生成一边显示”的流式回复，`useDownloadProgress` 或 `isWaitingForLoad` 会在消息区显示模型下载或加载进度。用户还能编辑旧消息、取消生成、复制回复；如果云模型未登录，输入框上方会出现 `DisplayLogin` 登录条。这个屏幕是同一个 `<Chat>` 组件的另一分支，URL 从新建状态变成具体 `chatId`。

```mermaid
stateDiagram-v2
    [*] --> NewChat
    NewChat: 新建对话（/）
    NewChat --> Conversation: 输入第一条消息并提交，chat_created 后跳转
    Conversation: 对话进行中（/c/chatId）
    Conversation --> Conversation: 继续发消息或编辑旧消息后重发
```

## 2. Open one screen and read the component tree

## 选定屏幕

已有会话的聊天主区（`Chat`）。  
说明：`ChatSidebar` 是应用外壳，和 `Chat` 在窗口里并列；但 `Chat.tsx` 的根 JSX 只负责右侧聊天主区。为避免把外层导航误画成 `Chat` 的子节点，下面三张视图都聚焦 `Chat` 根组件。

---

## 1. 可见线框

```text
聊天主区（Chat）
├─ 消息滚动区（section）
│  └─ 消息列表（MessageList）
└─ 底部停靠区（div）
   ├─ 模型更新提示（DisplayStale，条件显示）
   ├─ 登录提示（DisplayLogin，条件显示）
   └─ 输入表单（ChatForm）
      ├─ 附件预览（ImageThumbnail，条件显示）
      ├─ 文本输入框（textarea）
      ├─ 思考级别按钮（ThinkButton）
      ├─ 联网搜索按钮（WebSearchButton）
      ├─ 模型选择器（ModelPicker）
      ├─ 发送/停止按钮（button）
      ├─ 错误提示（ErrorMessage，条件显示）
      └─ 表单内登录提示（DisplayLogin，条件显示）
```

`FileUpload` 是包住整个聊天主区的透明上传层，线框里不画成可见矩形；它在组件树和 JSX 中出现。

---

## 2. 组件树

- `<Chat>` (`app/ui/app/src/components/Chat.tsx`)
  - `<FileUpload>` (`app/ui/app/src/components/FileUpload.tsx`) — 不可见上传包装层
    - `<main>`（原生元素；`Chat.tsx`）
      - `<section>`（原生元素；`Chat.tsx`）
        - `<MessageList>` (`app/ui/app/src/components/MessageList.tsx`)
      - `<div>` 底部停靠区（原生元素；`Chat.tsx`）
        - `<DisplayStale>` (`app/ui/app/src/components/DisplayStale.tsx`) — 条件显示
        - `<DisplayLogin>` (`app/ui/app/src/components/DisplayLogin.tsx`) — 条件显示
        - `<ChatForm>` (`app/ui/app/src/components/ChatForm.tsx`)
          - `<ImageThumbnail>` (`app/ui/app/src/components/ImageThumbnail.tsx`) — 条件显示
          - `<textarea>`（原生元素；`ChatForm.tsx`）
          - `<ThinkButton>` (`app/ui/app/src/components/ThinkButton.tsx`)
          - `<WebSearchButton>` (`app/ui/app/src/components/WebSearchButton.tsx`)
          - `<ModelPicker>` (`app/ui/app/src/components/ModelPicker.tsx`)
          - `<button>` 发送/停止按钮（原生元素；`ChatForm.tsx`）
          - `<ErrorMessage>` (`app/ui/app/src/components/ErrorMessage.tsx`) — 条件显示
          - `<DisplayLogin>` (`app/ui/app/src/components/DisplayLogin.tsx`) — 条件显示

`ChatForm` 的内部控件由 `ChatForm.tsx` 自己渲染；在 `Chat.tsx` 的根 JSX 里，它整体折叠成一个 `<ChatForm>` 标签。

---

## 3. 根组件 JSX 摘录

`app/ui/app/src/components/Chat.tsx` 的已有会话分支：

```tsx
return chatId === "new" || chatQuery ? (
  <FileUpload
    onFilesAdded={handleFilesProcessed}
    selectedModel={selectedModel}
    hasVisionCapability={hasVisionCapability}
  >
    {chatId === "new" ? (
      /* 新会话空状态：居中的 ChatForm */
      <div className="flex flex-col h-screen justify-center relative">
        <div className="px-6">
          <ChatForm hasMessages={false} onSubmit={handleChatFormSubmit} ... />
        </div>
      </div>
    ) : (
      <main className="flex h-screen w-full flex-col relative ...">
        <section ref={containerRef} className="flex-1 overflow-y-auto ...">
          <MessageList
            messages={messages}
            spacerHeight={spacerHeight}
            isWaitingForLoad={isWaitingForLoad}
            isStreaming={isStreaming}
            downloadProgress={downloadProgress}
            error={chatError}
            browserToolResult={browserToolResult}
          />
        </section>

        <div className="flex-shrink-0 sticky bottom-0 z-20">
          {selectedModel && shouldShowStaleDisplay && (
            <div className="pb-2">
              <DisplayStale model={selectedModel} ... />
            </div>
          )}
          {chatError && chatError.code === "cloud_unauthorized" && (
            <div className="pb-2">
              <DisplayLogin error={chatError} />
            </div>
          )}
          <ChatForm hasMessages={messages.length > 0} ... />
        </div>
      </main>
    )}
  </FileUpload>
) : (
  <div>Loading...</div>
);
```

这些矩形和 JSX 是同一棵树：`FileUpload` 包住 `main`，`main` 里一个可滚动的 `section` 放消息列表，另一个停靠 `div` 依次放条件提示和输入表单。

---

## 4. 带走一句话

这屏的组织方式是“组合式组件树”：可见的大盒子对应父组件，小盒子对应子组件；`Chat` 只负责布局、条件显示和把职责委托出去，消息、提示和输入表单各自在自己的组件里生长。

## 3. Trace one click through the five trigger kinds

**追踪动作：在新会话里发送第一条消息**

1. **Step 1 — click：点击侧边栏的 Chat 导航项**  
   用户可能正停在 Apps、Settings 或某个旧会话里；点下 Chat 后，导航项获得焦点/按下反馈，TanStack Router 开始准备切换页面，而不是整页刷新。触发的是 `app/ui/app/src/components/AppSidebar.tsx` 里的 `<Link to="/c/$chatId" params={{ chatId: "new" }} ...>`。React 先处理这次合成点击事件，`Link` 再拦截浏览器默认跳转，把控制权交给客户端路由。

2. **Step 2 — route：新会话页 `/c/new` 挂载**  
   点击之后真正把画面换掉的是路由触发器：TanStack Router 匹配到 `/c/$chatId`，把 `chatId` 设成 `"new"`，于是 `Chat` 组件出现。用户从旧页面进入一个只有输入框的空聊天页；`app/ui/app/src/components/Chat.tsx` 里随之执行 `const chatQuery = useChat(chatId === "new" ? "" : chatId);`。框架根据路由参数重新渲染组件树，`ChatForm` 被挂到新会话的 `chatId` 上。

3. **Step 3 — submit：输入文字并发送消息**  
   页面挂载后，用户把文字交给表单，这时新的触发器是 submit：输入框里的草稿进入发送流程，界面进入“已提交、等待回复”的状态。触发点是 `app/ui/app/src/components/Chat.tsx` 里的 `onSubmit={handleChatFormSubmit}`，处理器内部调用 `sendMessageMutation.mutate({ ... })`。React 处理表单提交事件，TanStack Query 的 mutation 负责发请求并跟踪 pending 状态，所以按钮和消息区可以根据发送状态更新。

4. **Step 4 — route：`chat_created` 事件切到真实会话 URL**  
   服务端确认新会话后，流程交给一次代码主动触发的路由变化：URL 从 `/c/new`（或掩码后的 `/`）变成 `/c/<chatId>`，`Chat` 组件拿到真正的会话 id。触发的是 `app/ui/app/src/components/Chat.tsx` 里的 `navigate({ to: "/c/$chatId", params: { chatId: event.chatId } })`。TanStack Router 更新路由参数并重新渲染，浏览器不会重新加载整页；这一步让“临时新会话”变成可查询、可分享的真实会话。

5. **Step 5 — query：`useChat` 查询结果落地，消息列表出现**  
   URL 变成真实 `chatId` 后，新的触发器是查询结果落地：用户先看到空列表或加载状态，随后自己的消息和助手回复被填进 `MessageList`。关键是 `app/ui/app/src/components/Chat.tsx` 里的 `const chatQuery = useChat(chatId === "new" ? "" : chatId);`，以及 `const allMessages = chatQuery?.data?.chat?.messages ?? [];`。TanStack Query 从缓存或网络拿到会话数据，数据到达后触发 React 重新渲染，组件树把新消息画到屏幕上。

6. **Step 6 — effect：自动滚动到最新消息**  
   消息进入 DOM 后，最后接管的是 effect：用户看到的滚动位置从旧位置跳到会话底部，最新消息完整露出。触发的是 `app/ui/app/src/components/Chat.tsx` 里的 `useLayoutEffect`，其中执行 `containerRef.current.scrollTop = containerRef.current.scrollHeight;`。React 在 DOM 提交后、浏览器绘制前运行 layout effect，所以滚动调整不会先闪一下旧位置；同一片区域还配合 `useMessageAutoscroll` 处理流式消息增长。

**这段追踪揭示了什么**  
这段路径说明 UI 不是由“点击直接改页面”堆出来的，而是路由、表单状态、服务端数据和 DOM effect 分层协作：TanStack Router 管理会话身份，React 本地状态管理输入，TanStack Query 管理消息数据，effect 只处理滚动这类浏览器副作用。每个用户动作都沿着同一棵组件树传播，最终由状态变化触发重新渲染；这也是为什么一个“发送消息”的点击会同时经过 click、submit、route、query 和 effect 五种触发源。
