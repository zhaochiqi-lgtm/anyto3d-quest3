package dev.dsh.stereowindow;

import android.util.Log;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;

/**
 * Tiny LAN web server that shares the headset's left-eye view so any device on the same Wi-Fi
 * can watch it in a browser.
 *   GET /             -> HTML page with an MJPEG <img src="/stream">
 *   GET /stream       -> multipart/x-mixed-replace live frames (JPEG)
 *   GET /snapshot.jpg -> latest single JPEG
 */
final class LanWebServer {
    private static final String TAG = "LanWebServer";

    private final int port;
    private ServerSocket server;
    private Thread acceptThread;
    private volatile boolean running;
    private volatile byte[] frame;
    private volatile long seq;
    private final Object signal = new Object();

    LanWebServer(int port) {
        this.port = port;
    }

    void start() throws IOException {
        ServerSocket ss = new ServerSocket();
        ss.setReuseAddress(true);
        ss.bind(new InetSocketAddress(InetAddress.getByName("0.0.0.0"), port));
        server = ss;
        running = true;
        acceptThread = new Thread(this::acceptLoop, "lanweb-accept");
        acceptThread.setDaemon(true);
        acceptThread.start();
        Log.i(TAG, "listening on 0.0.0.0:" + port);
    }

    void stop() {
        running = false;
        try {
            if (server != null) server.close();
        } catch (Throwable ignored) {}
        server = null;
        synchronized (signal) {
            signal.notifyAll();
        }
    }

    boolean isRunning() {
        return running;
    }

    /** Publish a new JPEG frame (called from the GL thread at ~8 fps). */
    void publish(byte[] jpeg) {
        if (!running || jpeg == null) return;
        frame = jpeg;
        seq++;
        synchronized (signal) {
            signal.notifyAll();
        }
    }

    private void acceptLoop() {
        while (running) {
            try {
                ServerSocket ss = server;
                if (ss == null) break;
                final Socket s = ss.accept();
                Thread t = new Thread(() -> handle(s), "lanweb-client");
                t.setDaemon(true);
                t.start();
            } catch (Throwable t) {
                if (running) {
                    try { Thread.sleep(100); } catch (InterruptedException ignored) {}
                }
            }
        }
    }

    private void handle(Socket s) {
        try {
            s.setSoTimeout(3000);
            InputStream in = s.getInputStream();
            StringBuilder sb = new StringBuilder();
            int b;
            while ((b = in.read()) >= 0) {
                sb.append((char) b);
                int len = sb.length();
                if (len >= 4 && sb.charAt(len - 4) == '\r' && sb.charAt(len - 3) == '\n'
                        && sb.charAt(len - 2) == '\r' && sb.charAt(len - 1) == '\n') break;
                if (len > 8192) break;
            }
            s.setSoTimeout(0);
            String path = "/";
            String[] parts = sb.toString().split(" ");
            if (parts.length >= 2) path = parts[1];
            int q = path.indexOf('?');
            if (q >= 0) path = path.substring(0, q);
            OutputStream out = s.getOutputStream();
            if (path.startsWith("/stream") || path.equals("/mjpeg")) {
                serveStream(out);
            } else if (path.startsWith("/snapshot")) {
                serveSnapshot(out);
            } else if (path.equals("/") || path.equals("/index.html")) {
                serveIndex(out);
            } else {
                byte[] body = "not found".getBytes(StandardCharsets.UTF_8);
                out.write(("HTTP/1.1 404 Not Found\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: "
                        + body.length + "\r\nConnection: close\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
                out.write(body);
                out.flush();
            }
        } catch (Throwable t) {
            // client disconnected or timed out
        } finally {
            try { s.close(); } catch (Throwable ignored) {}
        }
    }

    private void serveIndex(OutputStream out) throws IOException {
        // The page reads the MJPEG stream with fetch() and draws each frame on a canvas, so it can
        // detect a broken/stalled stream itself (share restart, Wi-Fi drop, tab backgrounded) and
        // reconnect automatically without the user refreshing the page.
        String html = "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
                + "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                + "<title>anyto3d 实时画面</title><style>"
                + "html,body{margin:0;height:100%;background:#000;overflow:hidden;font-family:system-ui,sans-serif}"
                + "body{display:flex;align-items:center;justify-content:center}"
                + "#screen{display:block;background:#000}"
                + "#status{position:fixed;left:50%;bottom:16px;transform:translateX(-50%);color:#dbe5f1;"
                + "font-size:14px;background:rgba(0,0,0,.6);padding:7px 14px;border-radius:999px;"
                + "white-space:nowrap;pointer-events:none;transition:opacity .25s;max-width:90vw}"
                + "#status.hide{opacity:0}"
                + "</style></head><body>"
                + "<canvas id='screen' width='2' height='2'></canvas>"
                + "<div id='status'>正在连接…</div>"
                + "<script>(function(){"
                + "var cv=document.getElementById('screen'),ctx=cv.getContext('2d');"
                + "var st=document.getElementById('status');"
                + "var lastW=0,lastH=0,lastFrame=Date.now(),gen=0,ctrl=null;"
                + "function status(t){if(t){st.textContent=t;st.classList.remove('hide');}else{st.classList.add('hide');}}"
                + "function fit(){if(!lastW||!lastH)return;var s=Math.min(window.innerWidth/lastW,window.innerHeight/lastH);"
                + "cv.style.width=Math.round(lastW*s)+'px';cv.style.height=Math.round(lastH*s)+'px';}"
                + "window.addEventListener('resize',fit);"
                + "function draw(blob){createImageBitmap(blob).then(function(bmp){"
                + "if(cv.width!==bmp.width||cv.height!==bmp.height){cv.width=bmp.width;cv.height=bmp.height;lastW=bmp.width;lastH=bmp.height;fit();}"
                + "ctx.drawImage(bmp,0,0);if(bmp.close)bmp.close();lastFrame=Date.now();status(null);}).catch(function(){});}"
                + "var cap=1048576,buf=new Uint8Array(cap),used=0,pos=0;"
                + "function ensure(n){if(used+n<=cap)return;var nc=cap;while(nc<used+n)nc*=2;var nb=new Uint8Array(nc);nb.set(buf.subarray(0,used));buf=nb;cap=nc;}"
                + "function ascii(a,b){var s='';for(var i=a;i<b;i++)s+=String.fromCharCode(buf[i]);return s;}"
                + "function findMarker(from){for(var i=from;i+4<=used;i++){if(buf[i]===13&&buf[i+1]===10&&buf[i+2]===13&&buf[i+3]===10)return i;}return -1;}"
                + "function parse(){while(true){var m=findMarker(pos);"
                + "if(m<0){if(pos>0){buf.copyWithin(0,pos,used);used-=pos;pos=0;}return;}"
                + "var hdr=ascii(pos,m);var mm=/Content-Length:\\s*(\\d+)/i.exec(hdr);"
                + "if(!mm){pos=m+4;continue;}"
                + "var len=parseInt(mm[1],10),start=m+4;if(used<start+len)return;"
                + "var jpg=buf.slice(start,start+len);pos=start+len;draw(new Blob([jpg],{type:'image/jpeg'}));}}"
                + "async function readLoop(body,myGen){var reader=body.getReader();while(true){"
                + "var r=await reader.read();if(r.done)break;if(myGen!==gen)return;"
                + "ensure(r.value.length);buf.set(r.value,used);used+=r.value.length;parse();"
                + "if(used>cap*3/4&&pos>0){buf.copyWithin(0,pos,used);used-=pos;pos=0;}}}"
                + "async function loop(){while(true){var myGen=++gen;ctrl=new AbortController();try{"
                + "var res=await fetch('/stream?t='+Date.now(),{cache:'no-store',signal:ctrl.signal});"
                + "if(!res.ok||!res.body)throw new Error('http '+res.status);await readLoop(res.body,myGen);"
                + "}catch(e){}if(myGen!==gen)continue;status('连接已断开，自动重连中…');"
                + "await new Promise(function(r){setTimeout(r,800);});}}"
                + "setInterval(function(){if(Date.now()-lastFrame>2500){gen++;try{if(ctrl)ctrl.abort();}catch(e){}lastFrame=Date.now();}},1000);"
                + "document.addEventListener('visibilitychange',function(){if(!document.hidden){lastFrame=Date.now()-3000;}});"
                + "loop();})();</script>"
                + "</body></html>";
        byte[] body = html.getBytes(StandardCharsets.UTF_8);
        out.write(("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\n"
                + "Content-Length: " + body.length + "\r\nConnection: close\r\n\r\n")
                .getBytes(StandardCharsets.US_ASCII));
        out.write(body);
        out.flush();
    }

    private void serveSnapshot(OutputStream out) throws IOException {
        byte[] f = frame;
        if (f == null) {
            out.write("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .getBytes(StandardCharsets.US_ASCII));
            out.flush();
            return;
        }
        out.write(("HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n"
                + "Content-Length: " + f.length + "\r\nConnection: close\r\n\r\n")
                .getBytes(StandardCharsets.US_ASCII));
        out.write(f);
        out.flush();
    }

    private void serveStream(OutputStream out) throws IOException {
        String boundary = "anyto3dframe";
        out.write(("HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=" + boundary
                + "\r\nCache-Control: no-store\r\nPragma: no-cache\r\nConnection: close\r\n\r\n")
                .getBytes(StandardCharsets.US_ASCII));
        out.flush();
        long lastSeq = -1;
        while (running) {
            byte[] f;
            long mySeq;
            synchronized (signal) {
                long deadline = System.currentTimeMillis() + 1000;
                while (running && seq == lastSeq) {
                    long wait = deadline - System.currentTimeMillis();
                    if (wait <= 0) break;
                    try { signal.wait(wait); } catch (InterruptedException e) { break; }
                }
                f = frame;
                mySeq = seq;
            }
            if (!running) break;
            if (f == null || mySeq == lastSeq) continue;
            lastSeq = mySeq;
            try {
                out.write(("--" + boundary + "\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + f.length + "\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
                out.write(f);
                out.write("\r\n".getBytes(StandardCharsets.US_ASCII));
                out.flush();
            } catch (IOException e) {
                break;
            }
        }
    }
}
