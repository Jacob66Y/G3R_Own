def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000)
    a=p.parse_args()
    import uvicorn
    uvicorn.run('g3r.demo.server:app',host=a.host,port=a.port)
if __name__=='__main__':main()
