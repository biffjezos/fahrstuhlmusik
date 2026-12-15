# fahrsthulmusik

1) Clone repository and deploy on Github Pages (from Actions)
2) Create a [vast.ai account](https://cloud.vast.ai/?ref_id=912077&creator_id=912077&name=fdm)
3) Create a custom template. Fill the fields
```
Template name
fsm <arbitrary name>

Image Path:Tag
ghcr.io/biffjezos/fahrstuhlmusik-backend:latest

Environment Variables
PORT: 8080
DATA_DIR: /app/data
API_TOKEN: <YOUR TOKEN>
CLOUDFLARE_TUNNEL: quick
ALLOWED_ORIGIN: <Your github domain eg. https://biffjezos.github.io> no /app_path>
```
5) Select the template (Templates -> My Templates -> fsm or Instances -> Select Template).
6) Find the best suiting machine an GPU backend for your needs and click rent
7) Copy Cloudflare url from the log (eg. 
