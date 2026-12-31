// Run with node export.cjs beside MotionForge.html. Requires @napi-rs/canvas and ffmpeg.
const fs=require('node:fs'), vm=require('node:vm'), {spawn}=require('node:child_process');
const canvas=require('@napi-rs/canvas').createCanvas(640,310);
const env=vm.createContext({document:{getElementById:()=>canvas},requestAnimationFrame:()=>0});
const source=fs.readFileSync(__dirname+'/MotionForge.html','utf8').split('<script>')[1].split('</script>')[0];
vm.runInContext(source,env);
const ff=spawn('ffmpeg',['-v','error','-n','-f','image2pipe','-framerate','30','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','MotionForge.mp4'],{stdio:['pipe','inherit','inherit']});
ff.on('exit',code=>process.exitCode=code||0);
async function render(){
 for(const [action,seconds] of [['idle',1],['walk',4],['run',4],['jump',3]]){
  env.action=action;
  for(let i=0;i<seconds*30;i++){
   env.ms=i*1000/30;
   vm.runInContext("mode=action; draw(ms); ctx.globalCompositeOperation='destination-over';ctx.fillStyle='#101c25';ctx.fillRect(0,0,640,310);ctx.globalCompositeOperation='source-over'",env);
   if(!ff.stdin.write(canvas.toBuffer('image/png')))await require('node:events').once(ff.stdin,'drain');
  }
 }
 ff.stdin.end();
}
render().catch(e=>{console.error(e);ff.kill();process.exitCode=1});
